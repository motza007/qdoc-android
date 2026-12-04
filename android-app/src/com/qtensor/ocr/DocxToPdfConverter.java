package com.qtensor.ocr;

import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Typeface;
import android.graphics.pdf.PdfDocument;
import android.text.Layout;
import android.text.StaticLayout;
import android.text.TextPaint;

import org.xmlpull.v1.XmlPullParser;
import org.xmlpull.v1.XmlPullParserFactory;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

/**
 * Pure Android SDK vector DOCX -> PDF converter (zero external dependencies).
 * Parses word/document.xml using XmlPullParser and renders paragraphs, Thai shaping,
 * headings, and tables cleanly onto vector A4 pages via android.graphics.pdf.PdfDocument.
 */
public final class DocxToPdfConverter {

    private static final int PAGE_W = 595;   // A4 portrait in PDF points (72 DPI)
    private static final int PAGE_H = 842;
    private static final int MARGIN = 44;
    private static final int CONTENT_W = PAGE_W - 2 * MARGIN;

    private static final class DocPara {
        String text = "";
        String style = "";
        Layout.Alignment align = Layout.Alignment.ALIGN_NORMAL;
        boolean bold = false;
        float fontSizeSp = 11.5f;
        boolean pageBreakBefore = false;
    }

    private static final class DocCell {
        String text = "";
        int colspan = 1;
        boolean bold = false;
        boolean shaded = false;
    }

    private static final class DocTable {
        final List<List<DocCell>> rows = new ArrayList<>();
    }

    private static final class DocElement {
        final DocPara para;
        final DocTable table;

        DocElement(DocPara p) {
            this.para = p;
            this.table = null;
        }

        DocElement(DocTable t) {
            this.para = null;
            this.table = t;
        }
    }

    private DocxToPdfConverter() {}

    public static int convert(InputStream docxIn, File outPdfFile) throws Exception {
        if (docxIn == null) throw new IOException("Invalid DOCX stream");
        byte[] docXml = extractDocumentXml(docxIn);
        if (docXml == null || docXml.length == 0) {
            throw new IOException("ไม่พบ word/document.xml ในไฟล์ DOCX");
        }

        List<DocElement> elements = parseDocumentXml(docXml);
        File parent = outPdfFile.getParentFile();
        if (parent != null && !parent.exists()) {
            parent.mkdirs();
        }

        PdfDocument doc = new PdfDocument();
        int pageNum = 0;
        PdfDocument.Page curPage = null;
        Canvas canvas = null;
        float curY = MARGIN;

        try {
            curPage = startNewPage(doc, ++pageNum);
            canvas = curPage.getCanvas();
            curY = MARGIN;

            TextPaint bodyPaint = new TextPaint(Paint.ANTI_ALIAS_FLAG);
            bodyPaint.setColor(0xFF0F172A);

            Paint borderPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
            borderPaint.setColor(0xFFCBD5E1);
            borderPaint.setStyle(Paint.Style.STROKE);
            borderPaint.setStrokeWidth(0.75f);

            Paint headerFill = new Paint();
            headerFill.setColor(0xFFF1F5F9);
            headerFill.setStyle(Paint.Style.FILL);

            for (DocElement el : elements) {
                if (el.para != null) {
                    DocPara p = el.para;
                    if (p.pageBreakBefore && curY > MARGIN + 4f) {
                        doc.finishPage(curPage);
                        curPage = startNewPage(doc, ++pageNum);
                        canvas = curPage.getCanvas();
                        curY = MARGIN;
                    }
                    String txt = p.text != null ? p.text : "";
                    if (txt.trim().isEmpty()) {
                        curY += 8f;
                        if (curY > PAGE_H - MARGIN) {
                            doc.finishPage(curPage);
                            curPage = startNewPage(doc, ++pageNum);
                            canvas = curPage.getCanvas();
                            curY = MARGIN;
                        }
                        continue;
                    }

                    float sz = p.fontSizeSp;
                    boolean isBold = p.bold;
                    float spaceBefore = 0f;
                    float spaceAfter = 5f;
                    if ("Heading1".equalsIgnoreCase(p.style) || "Title".equalsIgnoreCase(p.style)) {
                        sz = Math.max(sz, 16.5f);
                        isBold = true;
                        spaceBefore = 8f;
                        spaceAfter = 6f;
                    } else if ("Heading2".equalsIgnoreCase(p.style) || "Subtitle".equalsIgnoreCase(p.style)) {
                        sz = Math.max(sz, 14f);
                        isBold = true;
                        spaceBefore = 6f;
                        spaceAfter = 5f;
                    } else if ("Heading3".equalsIgnoreCase(p.style)) {
                        sz = Math.max(sz, 12.5f);
                        isBold = true;
                        spaceBefore = 4f;
                        spaceAfter = 4f;
                    }

                    bodyPaint.setTextSize(sz);
                    bodyPaint.setTypeface(isBold ? Typeface.DEFAULT_BOLD : Typeface.DEFAULT);

                    StaticLayout sl = StaticLayout.Builder
                            .obtain(txt, 0, txt.length(), bodyPaint, CONTENT_W)
                            .setAlignment(p.align)
                            .setLineSpacing(1.5f, 1.12f)
                            .setIncludePad(false)
                            .build();

                    float h = sl.getHeight();
                    if (curY > MARGIN + 4f && curY + spaceBefore + h > PAGE_H - MARGIN) {
                        doc.finishPage(curPage);
                        curPage = startNewPage(doc, ++pageNum);
                        canvas = curPage.getCanvas();
                        curY = MARGIN;
                        spaceBefore = 0f;
                    }

                    curY += spaceBefore;
                    canvas.save();
                    canvas.translate(MARGIN, curY);
                    sl.draw(canvas);
                    canvas.restore();
                    curY += h + spaceAfter;

                } else if (el.table != null && !el.table.rows.isEmpty()) {
                    DocTable tbl = el.table;
                    int maxCols = 1;
                    for (List<DocCell> row : tbl.rows) {
                        int spanSum = 0;
                        for (DocCell c : row) spanSum += Math.max(1, c.colspan);
                        if (spanSum > maxCols) maxCols = spanSum;
                    }

                    float colW = (float) CONTENT_W / (float) maxCols;
                    float padX = 5f;
                    float padY = 4f;
                    curY += 4f;

                    for (int ri = 0; ri < tbl.rows.size(); ri++) {
                        List<DocCell> row = tbl.rows.get(ri);
                        List<StaticLayout> cellLayouts = new ArrayList<>(row.size());
                        List<Float> cellWidths = new ArrayList<>(row.size());

                        float rowH = 18f;
                        for (DocCell c : row) {
                            float cw = Math.max(24f, colW * Math.max(1, c.colspan));
                            cellWidths.add(cw);
                            int textW = Math.max(12, Math.round(cw - 2f * padX));
                            bodyPaint.setTextSize(10.5f);
                            bodyPaint.setTypeface((c.bold || ri == 0) ? Typeface.DEFAULT_BOLD : Typeface.DEFAULT);
                            String ct = (c.text != null) ? c.text : "";
                            StaticLayout sl = StaticLayout.Builder
                                    .obtain(ct, 0, ct.length(), bodyPaint, textW)
                                    .setAlignment(Layout.Alignment.ALIGN_NORMAL)
                                    .setLineSpacing(1.0f, 1.08f)
                                    .setIncludePad(false)
                                    .build();
                            cellLayouts.add(sl);
                            float ch = sl.getHeight() + 2f * padY;
                            if (ch > rowH) rowH = ch;
                        }

                        if (curY > MARGIN + 4f && curY + rowH > PAGE_H - MARGIN) {
                            doc.finishPage(curPage);
                            curPage = startNewPage(doc, ++pageNum);
                            canvas = curPage.getCanvas();
                            curY = MARGIN;
                        }

                        float curX = MARGIN;
                        for (int ci = 0; ci < row.size(); ci++) {
                            DocCell c = row.get(ci);
                            float cw = cellWidths.get(ci);
                            if (c.shaded || ri == 0) {
                                canvas.drawRect(curX, curY, curX + cw, curY + rowH, headerFill);
                            }
                            canvas.drawRect(curX, curY, curX + cw, curY + rowH, borderPaint);

                            canvas.save();
                            canvas.clipRect(curX + 1f, curY + 1f, curX + cw - 1f, curY + rowH - 1f);
                            canvas.translate(curX + padX, curY + padY);
                            cellLayouts.get(ci).draw(canvas);
                            canvas.restore();

                            curX += cw;
                        }
                        curY += rowH;
                    }
                    curY += 8f;
                }
            }

            if (curPage != null) {
                doc.finishPage(curPage);
                curPage = null;
            }
            try (FileOutputStream fos = new FileOutputStream(outPdfFile)) {
                doc.writeTo(fos);
                fos.flush();
            }
            return pageNum;
        } finally {
            if (curPage != null) {
                try {
                    doc.finishPage(curPage);
                } catch (Exception ignored) {}
            }
            doc.close();
        }
    }

    private static PdfDocument.Page startNewPage(PdfDocument doc, int pageNumber) {
        PdfDocument.PageInfo info = new PdfDocument.PageInfo.Builder(PAGE_W, PAGE_H, pageNumber).create();
        PdfDocument.Page page = doc.startPage(info);
        page.getCanvas().drawColor(Color.WHITE);
        return page;
    }

    private static byte[] extractDocumentXml(InputStream docxIn) throws IOException {
        try (ZipInputStream zis = new ZipInputStream(docxIn)) {
            ZipEntry entry;
            byte[] buf = new byte[16384];
            while ((entry = zis.getNextEntry()) != null) {
                String name = entry.getName();
                if ("word/document.xml".equalsIgnoreCase(name)) {
                    ByteArrayOutputStream out = new ByteArrayOutputStream(65536);
                    int n;
                    while ((n = zis.read(buf)) > 0) out.write(buf, 0, n);
                    return out.toByteArray();
                }
            }
        }
        return null;
    }

    private static List<DocElement> parseDocumentXml(byte[] xmlBytes) throws Exception {
        List<DocElement> out = new ArrayList<>();
        XmlPullParserFactory factory = XmlPullParserFactory.newInstance();
        factory.setNamespaceAware(true);
        XmlPullParser xpp = factory.newPullParser();
        xpp.setInput(new ByteArrayInputStream(xmlBytes), "UTF-8");

        boolean inBody = false;
        int tblDepth = 0;
        DocTable curTable = null;
        List<DocCell> curRow = null;
        DocCell curCell = null;
        boolean inTcPr = false;

        boolean inPara = false;
        boolean inPPr = false;
        boolean inRPr = false;
        DocPara curPara = null;
        StringBuilder paraText = new StringBuilder();

        int ev = xpp.getEventType();
        while (ev != XmlPullParser.END_DOCUMENT) {
            String tag = localName(xpp.getName());
            if (ev == XmlPullParser.START_TAG) {
                if ("body".equals(tag)) {
                    inBody = true;
                } else if (inBody) {
                    if ("tbl".equals(tag)) {
                        if (tblDepth == 0) {
                            curTable = new DocTable();
                        }
                        tblDepth++;
                    } else if ("tr".equals(tag) && tblDepth == 1 && curTable != null) {
                        curRow = new ArrayList<>();
                    } else if ("tc".equals(tag) && tblDepth == 1 && curRow != null) {
                        curCell = new DocCell();
                    } else if ("tcPr".equals(tag) && curCell != null && tblDepth == 1) {
                        inTcPr = true;
                    } else if ("gridSpan".equals(tag) && inTcPr && curCell != null) {
                        String v = attrVal(xpp, "val");
                        if (v != null) {
                            try { curCell.colspan = Math.max(1, Integer.parseInt(v)); } catch (Exception ignored) {}
                        }
                    } else if ("shd".equals(tag) && inTcPr && curCell != null) {
                        String fill = attrVal(xpp, "fill");
                        if (fill != null && !fill.isEmpty() && !"auto".equalsIgnoreCase(fill) && !"FFFFFF".equalsIgnoreCase(fill)) {
                            curCell.shaded = true;
                        }
                    } else if ("p".equals(tag)) {
                        inPara = true;
                        curPara = new DocPara();
                        paraText.setLength(0);
                    } else if (inPara && "pPr".equals(tag)) {
                        inPPr = true;
                    } else if (inPara && "rPr".equals(tag)) {
                        inRPr = true;
                    } else if (inPPr && curPara != null && "pStyle".equals(tag)) {
                        String v = attrVal(xpp, "val");
                        if (v != null) curPara.style = v;
                    } else if (inPPr && curPara != null && "jc".equals(tag)) {
                        String v = attrVal(xpp, "val");
                        if ("center".equalsIgnoreCase(v)) curPara.align = Layout.Alignment.ALIGN_CENTER;
                        else if ("right".equalsIgnoreCase(v)) curPara.align = Layout.Alignment.ALIGN_OPPOSITE;
                    } else if (inPPr && curPara != null && "pageBreakBefore".equals(tag)) {
                        curPara.pageBreakBefore = true;
                    } else if (inRPr && curPara != null && "b".equals(tag)) {
                        String v = attrVal(xpp, "val");
                        if (!"0".equals(v) && !"false".equalsIgnoreCase(v)) {
                            curPara.bold = true;
                            if (curCell != null) curCell.bold = true;
                        }
                    } else if (inRPr && curPara != null && "sz".equals(tag)) {
                        String v = attrVal(xpp, "val");
                        if (v != null) {
                            try {
                                float hp = Float.parseFloat(v);
                                if (hp > 8f && hp < 120f) curPara.fontSizeSp = hp * 0.5f;
                            } catch (Exception ignored) {}
                        }
                    } else if (inPara && ("t".equals(tag))) {
                        paraText.append(xpp.nextText());
                    } else if (inPara && "tab".equals(tag)) {
                        paraText.append("    ");
                    } else if (inPara && "br".equals(tag)) {
                        String type = attrVal(xpp, "type");
                        if ("page".equalsIgnoreCase(type) && curPara != null && tblDepth == 0) {
                            curPara.pageBreakBefore = true;
                        } else {
                            paraText.append('\n');
                        }
                    }
                }
            } else if (ev == XmlPullParser.END_TAG && inBody) {
                if ("body".equals(tag)) {
                    inBody = false;
                } else if ("pPr".equals(tag)) {
                    inPPr = false;
                } else if ("rPr".equals(tag)) {
                    inRPr = false;
                } else if ("tcPr".equals(tag)) {
                    inTcPr = false;
                } else if ("p".equals(tag) && inPara) {
                    String txt = paraText.toString();
                    if (curCell != null && tblDepth == 1) {
                        if (!txt.isEmpty()) {
                            if (!curCell.text.isEmpty()) curCell.text += "\n";
                            curCell.text += txt;
                        }
                    } else if (tblDepth == 0 && curPara != null) {
                        curPara.text = txt;
                        out.add(new DocElement(curPara));
                    }
                    inPara = false;
                    curPara = null;
                } else if ("tc".equals(tag) && tblDepth == 1 && curRow != null && curCell != null) {
                    curRow.add(curCell);
                    curCell = null;
                } else if ("tr".equals(tag) && tblDepth == 1 && curTable != null && curRow != null) {
                    if (!curRow.isEmpty()) curTable.rows.add(curRow);
                    curRow = null;
                } else if ("tbl".equals(tag)) {
                    if (tblDepth == 1 && curTable != null) {
                        out.add(new DocElement(curTable));
                        curTable = null;
                    }
                    if (tblDepth > 0) tblDepth--;
                }
            }
            ev = xpp.next();
        }
        return out;
    }

    private static String localName(String qname) {
        if (qname == null) return "";
        int idx = qname.indexOf(':');
        return (idx >= 0) ? qname.substring(idx + 1) : qname;
    }

    private static String attrVal(XmlPullParser xpp, String attrLocal) {
        for (int i = 0; i < xpp.getAttributeCount(); i++) {
            String n = localName(xpp.getAttributeName(i));
            if (attrLocal.equals(n)) return xpp.getAttributeValue(i);
        }
        return null;
    }
}
