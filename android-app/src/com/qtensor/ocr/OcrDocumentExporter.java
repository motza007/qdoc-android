package com.qtensor.ocr;

import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

/**
 * Exports OCR / Markdown documents into richly formatted OOXML (.docx) with native Word tables
 * (supporting HTML tables, colspan, Markdown pipe tables, headings, callouts, lists, and page breaks)
 * as well as clean readable plain text (.txt) without raw markup noise.
 */
public final class OcrDocumentExporter {
    private static final int CONTENT_WIDTH_DXA = 9746; // A4 (11906) - left/right margins (2 * 1080)

    private static final Pattern PAGE_BREAK_PAT =
            Pattern.compile("(?is)<!--\\s*PAGE_BREAK\\s*-->");
    private static final Pattern HTML_TABLE_PAT =
            Pattern.compile("(?is)<table\\b[^>]*>(.*?)</table>");
    private static final Pattern HTML_TR_PAT =
            Pattern.compile("(?is)<tr\\b[^>]*>(.*?)</tr>");
    private static final Pattern HTML_CELL_PAT =
            Pattern.compile("(?is)<(th|td)\\b([^>]*)>(.*?)</\\1>");
    private static final Pattern COLSPAN_PAT =
            Pattern.compile("(?is)\\bcolspan\\s*=\\s*[\"']?(\\d+)");
    private static final Pattern ROWSPAN_PAT =
            Pattern.compile("(?is)\\browspan\\s*=\\s*[\"']?(\\d+)");
    private static final Pattern HTML_STRIP_PAT =
            Pattern.compile("(?is)</?[^>]+>");
    private static final Pattern PIPE_SEP_PAT =
            Pattern.compile("^\\|(?:\\s*:?-{2,}:?\\s*\\|)+\\s*$");
    private static final Pattern ORDERED_PREFIX_PAT =
            Pattern.compile("^((?:\\([0-9ก-๙a-zA-Z]+\\)|(?:[0-9]+|[๐-๙]+)(?:\\.(?:[0-9]+|[๐-๙]+))*\\.?|[ก-ฮ]\\.))\\s+(.*)$");
    private static final Pattern MATH_PAT =
            Pattern.compile("(\\$\\$.*?\\$\\$|\\$[^\\n$]+?\\$|\\\\\\[.*?\\\\\\]|\\\\\\(.*?\\\\\\))", Pattern.DOTALL);
    private static final Pattern BBOX_TAG_PAT =
            Pattern.compile("(?is)<!--\\s*BBOX:([0-9.]+),([0-9.]+),([0-9.]+),([0-9.]+),([^>]*?)\\s*-->");
    private static final Pattern TABSEG_PAT =
            Pattern.compile("(?is)<!--\\s*TABSEG:([0-9.]+)\\s*-->");
    private static final Pattern FRAC_PAT =
            Pattern.compile("(?is)<frac>(.*?)\\|(.*?)</frac>");
    private static final Pattern FRAC_SAFE_PAT =
            Pattern.compile("\\uE001([^\\uE002]*)\\uE002([^\\uE003]*)\\uE003");

    private static final class DocLayoutBlock {
        final float x1, y1, x2, y2;
        final String cls;
        final String rawBody;
        DocLayoutBlock(float x1, float y1, float x2, float y2, String cls, String rawBody) {
            this.x1 = x1; this.y1 = y1; this.x2 = x2; this.y2 = y2;
            this.cls = cls; this.rawBody = rawBody;
        }
        float w() { return Math.max(0.01f, x2 - x1); }
        float h() { return Math.max(0.01f, y2 - y1); }
    }
    private static final Pattern LINK_PAT =
            Pattern.compile("\\[([^\\]]+)\\]\\(([^)]+)\\)");
    private static final Pattern MD_UNESCAPE_PAT =
            Pattern.compile("\\\\([\\\\*_{}\\[\\]()#+\\-.!|])");

    private static final class DocCell {
        final String text;
        final int colspan;
        final int rowspan;
        final boolean isHeader;

        DocCell(String text, int colspan, boolean isHeader) {
            this(text, colspan, 1, isHeader);
        }

        DocCell(String text, int colspan, int rowspan, boolean isHeader) {
            this.text = text;
            this.colspan = Math.max(1, colspan);
            this.rowspan = Math.max(1, rowspan);
            this.isHeader = isHeader;
        }
    }

    private OcrDocumentExporter() {}

    public static void writeDocx(OutputStream out, String rawContent) throws IOException {
        if (out == null) return;
        ZipOutputStream zos = new ZipOutputStream(out);

        String contentTypes = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
                + "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">"
                + "<Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>"
                + "<Default Extension=\"xml\" ContentType=\"application/xml\"/>"
                + "<Override PartName=\"/word/document.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml\"/>"
                + "<Override PartName=\"/word/styles.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml\"/>"
                + "</Types>";

        String rels = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
                + "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">"
                + "<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" Target=\"word/document.xml\"/>"
                + "</Relationships>";

        String docRels = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
                + "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">"
                + "<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles\" Target=\"styles.xml\"/>"
                + "</Relationships>";

        String stylesXml = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
                + "<w:styles xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\">"
                + "<w:docDefaults>"
                + "<w:rPrDefault><w:rPr>"
                + "<w:rFonts w:ascii=\"Sarabun\" w:hAnsi=\"Sarabun\" w:cs=\"Sarabun\" w:eastAsia=\"Sarabun\"/>"
                + "<w:sz w:val=\"22\"/><w:szCs w:val=\"22\"/>"
                + "<w:color w:val=\"0F172A\"/>"
                + "</w:rPr></w:rPrDefault>"
                + "<w:pPrDefault><w:pPr>"
                + "<w:spacing w:after=\"100\" w:line=\"276\" w:lineRule=\"auto\"/>"
                + "</w:pPr></w:pPrDefault>"
                + "</w:docDefaults>"
                + "<w:style w:type=\"paragraph\" w:styleId=\"Normal\" w:default=\"1\"><w:name w:val=\"Normal\"/></w:style>"
                + "<w:style w:type=\"paragraph\" w:styleId=\"Heading1\"><w:name w:val=\"heading 1\"/>"
                + "<w:basedOn w:val=\"Normal\"/><w:next w:val=\"Normal\"/>"
                + "<w:pPr><w:keepNext/><w:spacing w:before=\"220\" w:after=\"120\"/></w:pPr>"
                + "<w:rPr><w:b/><w:bCs/><w:sz w:val=\"32\"/><w:szCs w:val=\"32\"/><w:color w:val=\"0F172A\"/></w:rPr></w:style>"
                + "<w:style w:type=\"paragraph\" w:styleId=\"Heading2\"><w:name w:val=\"heading 2\"/>"
                + "<w:basedOn w:val=\"Normal\"/><w:next w:val=\"Normal\"/>"
                + "<w:pPr><w:keepNext/><w:spacing w:before=\"180\" w:after=\"100\"/></w:pPr>"
                + "<w:rPr><w:b/><w:bCs/><w:sz w:val=\"28\"/><w:szCs w:val=\"28\"/><w:color w:val=\"0F172A\"/></w:rPr></w:style>"
                + "<w:style w:type=\"paragraph\" w:styleId=\"Heading3\"><w:name w:val=\"heading 3\"/>"
                + "<w:basedOn w:val=\"Normal\"/><w:next w:val=\"Normal\"/>"
                + "<w:pPr><w:keepNext/><w:spacing w:before=\"140\" w:after=\"80\"/></w:pPr>"
                + "<w:rPr><w:b/><w:bCs/><w:sz w:val=\"25\"/><w:szCs w:val=\"25\"/><w:color w:val=\"0F172A\"/></w:rPr></w:style>"
                + "</w:styles>";

        StringBuilder bodyXml = new StringBuilder();
        bodyXml.append("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>")
                .append("<w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"")
                .append(" xmlns:m=\"http://schemas.openxmlformats.org/officeDocument/2006/math\">")
                .append("<w:body>");

        String[] rawPages = (rawContent != null ? rawContent : "").split("<!--\\s*PAGE_BREAK\\s*-->");
        boolean wrotePage = false;
        for (String rawPage : rawPages) {
            if (rawPage == null || rawPage.trim().isEmpty()) continue;
            if (wrotePage) {
                bodyXml.append("<w:p><w:r><w:br w:type=\"page\"/></w:r></w:p>");
            }
            List<DocLayoutBlock> layoutBlocks = parseDocLayoutBlocks(rawPage);
            if (!layoutBlocks.isEmpty()) {
                append2DSpatialLayout(bodyXml, layoutBlocks);
            } else {
                String prepared = preparePreservingHtmlTables(rawPage);
                appendDocumentBlocks(bodyXml, prepared, CONTENT_WIDTH_DXA, null);
            }
            wrotePage = true;
        }
        if (!wrotePage) {
            bodyXml.append("<w:p/>");
        }

        bodyXml.append("<w:sectPr>")
                .append("<w:pgSz w:w=\"11906\" w:h=\"16838\"/>")
                .append("<w:pgMar w:top=\"1080\" w:right=\"1080\" w:bottom=\"1080\" w:left=\"1080\" w:header=\"720\" w:footer=\"720\"/>")
                .append("</w:sectPr>")
                .append("</w:body></w:document>");

        writeZipEntry(zos, "[Content_Types].xml", contentTypes);
        writeZipEntry(zos, "_rels/.rels", rels);
        writeZipEntry(zos, "word/_rels/document.xml.rels", docRels);
        writeZipEntry(zos, "word/styles.xml", stylesXml);
        writeZipEntry(zos, "word/document.xml", bodyXml.toString());
        zos.finish();
        zos.flush();
    }

    public static void writeMultiPageDocx(OutputStream out, List<String> pageMarkdowns) throws IOException {
        if (out == null) return;
        StringBuilder sb = new StringBuilder();
        if (pageMarkdowns != null) {
            for (String p : pageMarkdowns) {
                if (p == null || p.trim().isEmpty()) continue;
                if (sb.length() > 0) sb.append("\n\n<!-- PAGE_BREAK -->\n\n");
                sb.append(p.trim());
            }
        }
        writeDocx(out, sb.toString());
    }

    public static String toCleanPlainText(String rawContent) {
        String prepared = preparePreservingHtmlTables(rawContent);
        prepared = TABSEG_PAT.matcher(prepared).replaceAll("");
        prepared = FRAC_PAT.matcher(prepared).replaceAll("($1/$2)");
        StringBuilder out = new StringBuilder();

        // Replace HTML tables with aligned plain text first
        Matcher m = HTML_TABLE_PAT.matcher(prepared);
        StringBuffer sb = new StringBuffer();
        while (m.find()) {
            List<List<DocCell>> rows = parseHtmlTableRows(m.group(1));
            String txtTbl = formatPlainTable(rows);
            m.appendReplacement(sb, Matcher.quoteReplacement("\n" + txtTbl + "\n"));
        }
        m.appendTail(sb);

        String[] lines = sb.toString().split("\\r?\\n", -1);
        int i = 0;
        while (i < lines.length) {
            String trimmed = lines[i].trim();
            if (PAGE_BREAK_PAT.matcher(trimmed).matches()) {
                out.append("\n════════════════════════════════════════\n");
                i++;
                continue;
            }
            if (isPipeTableLine(trimmed)) {
                int j = i;
                List<String> pipeBlock = new ArrayList<>();
                while (j < lines.length && isPipeTableLine(lines[j].trim())) {
                    pipeBlock.add(lines[j].trim());
                    j++;
                }
                List<List<DocCell>> rows = parsePipeTableRows(pipeBlock);
                if (!rows.isEmpty()) {
                    out.append(formatPlainTable(rows)).append('\n');
                }
                i = j;
                continue;
            }
            if (trimmed.startsWith("#")) {
                int h = 0;
                while (h < trimmed.length() && h < 6 && trimmed.charAt(h) == '#') h++;
                if (h >= 1 && h <= 6) {
                    trimmed = trimmed.substring(h).trim();
                }
            } else if (trimmed.startsWith("> ")) {
                trimmed = "│ " + trimmed.substring(2).trim();
            } else if (trimmed.startsWith("- ") || trimmed.startsWith("* ") || trimmed.startsWith("+ ")) {
                trimmed = "• " + trimmed.substring(2).trim();
            } else if (trimmed.matches("^[-*_]{3,}$")) {
                trimmed = "────────────────────────";
            }
            out.append(stripInlineMarkdown(trimmed)).append('\n');
            i++;
        }
        return out.toString().replaceAll("\\n{3,}", "\n\n").trim() + "\n";
    }

    private static List<DocLayoutBlock> parseDocLayoutBlocks(String raw) {
        List<DocLayoutBlock> list = new ArrayList<>();
        if (raw == null || raw.isEmpty()) return list;
        Matcher bm = BBOX_TAG_PAT.matcher(raw);
        List<int[]> spans = new ArrayList<>();
        List<float[]> coords = new ArrayList<>();
        List<String> classes = new ArrayList<>();
        while (bm.find()) {
            try {
                float x1 = Float.parseFloat(bm.group(1));
                float y1 = Float.parseFloat(bm.group(2));
                float x2 = Float.parseFloat(bm.group(3));
                float y2 = Float.parseFloat(bm.group(4));
                String cls = bm.group(5) != null ? bm.group(5).trim() : "Text";
                spans.add(new int[]{bm.start(), bm.end()});
                coords.add(new float[]{Math.min(x1, x2), Math.min(y1, y2), Math.max(x1, x2), Math.max(y1, y2)});
                classes.add(cls);
            } catch (Exception ignored) {}
        }
        if (spans.isEmpty()) return list;
        for (int i = 0; i < spans.size(); i++) {
            int bodyStart = spans.get(i)[1];
            int bodyEnd = (i + 1 < spans.size()) ? spans.get(i + 1)[0] : raw.length();
            String body = raw.substring(bodyStart, bodyEnd).trim();
            if (body.isEmpty()) continue;
            float[] c = coords.get(i);
            list.add(new DocLayoutBlock(c[0], c[1], c[2], c[3], classes.get(i), body));
        }
        return list;
    }

    private static float[] computePageBounds(List<DocLayoutBlock> blocks, int startIdx) {
        float minX = 1.0f;
        float maxX = 0.0f;
        boolean found = false;
        for (int k = startIdx; k < blocks.size(); k++) {
            DocLayoutBlock b = blocks.get(k);
            minX = Math.min(minX, b.x1);
            maxX = Math.max(maxX, b.x2);
            found = true;
            if (PAGE_BREAK_PAT.matcher(b.rawBody).find()) break;
        }
        if (!found || maxX <= minX) {
            minX = 0.0f;
            maxX = 1.0f;
        }
        float span = Math.max(0.35f, maxX - minX);
        float center = 0.5f * (minX + maxX);
        return new float[]{minX, maxX, span, center};
    }

    private static String computeDocAlign(DocLayoutBlock b, float pageMinX, float pageMaxX, float pageSpan, float pageCenter) {
        if ("Table".equalsIgnoreCase(b.cls)) return null;
        float cx = 0.5f * (b.x1 + b.x2);
        boolean isHeading = "Title".equalsIgnoreCase(b.cls) || "Section-header".equalsIgnoreCase(b.cls);
        if (isHeading && Math.abs(cx - pageCenter) < 0.08f * pageSpan && b.w() < 0.78f * pageSpan) return "center";
        float relLeft = (b.x1 - pageMinX) / pageSpan;
        if (relLeft >= 0.55f && (pageMaxX - b.x2) <= 0.06f * pageSpan && b.w() < 0.42f * pageSpan) return "right";
        return null;
    }

    private static int computeIndentDxa(DocLayoutBlock b, float pageMinX, float pageSpan) {
        if ("Table".equalsIgnoreCase(b.cls)) return 0;
        float ratio = (b.x1 - pageMinX) / pageSpan;
        if (ratio < 0.035f) return 0;
        if (ratio > 0.68f) ratio = 0.68f;
        return Math.round(ratio * CONTENT_WIDTH_DXA);
    }

    private static void append2DSpatialLayout(StringBuilder xml, List<DocLayoutBlock> blocks) {
        float[] bounds = computePageBounds(blocks, 0);
        float pageMinX = bounds[0], pageMaxX = bounds[1], pageSpan = bounds[2], pageCenter = bounds[3];
        int i = 0;
        while (i < blocks.size()) {
            DocLayoutBlock first = blocks.get(i);
            if (PAGE_BREAK_PAT.matcher(first.rawBody).find()) {
                String before = first.rawBody.replaceAll("(?is)<!--\\s*PAGE_BREAK\\s*-->", "").trim();
                if (!before.isEmpty()) {
                    if ("TabRow".equalsIgnoreCase(first.cls)) {
                        appendTabRowParagraph(xml, before, pageMinX, pageSpan);
                    } else if ("Callout".equalsIgnoreCase(first.cls)) {
                        appendCalloutParagraph(xml, preparePreservingHtmlTables(before));
                    } else {
                        String jc = computeDocAlign(first, pageMinX, pageMaxX, pageSpan, pageCenter);
                        int indentDxa = (jc == null) ? computeIndentDxa(first, pageMinX, pageSpan) : 0;
                        appendDocumentBlocks(xml, preparePreservingHtmlTables(before), CONTENT_WIDTH_DXA, jc, indentDxa);
                    }
                }
                xml.append("<w:p><w:r><w:br w:type=\"page\"/></w:r></w:p>");
                i++;
                if (i < blocks.size()) {
                    bounds = computePageBounds(blocks, i);
                    pageMinX = bounds[0];
                    pageMaxX = bounds[1];
                    pageSpan = bounds[2];
                    pageCenter = bounds[3];
                }
                continue;
            }

            if ("TabRow".equalsIgnoreCase(first.cls)) {
                appendTabRowParagraph(xml, first.rawBody, pageMinX, pageSpan);
                i++;
                continue;
            }
            if ("Callout".equalsIgnoreCase(first.cls)) {
                appendCalloutParagraph(xml, preparePreservingHtmlTables(first.rawBody));
                i++;
                continue;
            }

            List<DocLayoutBlock> band = new ArrayList<>();
            band.add(first);
            int j = i + 1;
            while (j < blocks.size()) {
                DocLayoutBlock nxt = blocks.get(j);
                if (PAGE_BREAK_PAT.matcher(nxt.rawBody).find()) break;
                if ("TabRow".equalsIgnoreCase(nxt.cls) || "Callout".equalsIgnoreCase(nxt.cls)) break;
                float minY1 = first.y1, maxY2 = first.y2;
                for (DocLayoutBlock b : band) {
                    minY1 = Math.min(minY1, b.y1);
                    maxY2 = Math.max(maxY2, b.y2);
                }
                float ovY = Math.min(maxY2, nxt.y2) - Math.max(minY1, nxt.y1);
                float minH = Math.min(maxY2 - minY1, nxt.h());
                boolean sameBandY = ovY >= 0.35f * Math.max(0.01f, minH);
                boolean disjointX = true;
                for (DocLayoutBlock b : band) {
                    float ovX = Math.min(b.x2, nxt.x2) - Math.max(b.x1, nxt.x1);
                    if (ovX > 0.04f) {
                        disjointX = false;
                        break;
                    }
                }
                if (sameBandY && disjointX && band.size() < 3) {
                    band.add(nxt);
                    j++;
                } else {
                    break;
                }
            }

            if (band.size() >= 2) {
                band.sort((a, b) -> Float.compare(a.x1, b.x1));
                int leadDxa = Math.min(Math.round(0.55f * CONTENT_WIDTH_DXA), computeIndentDxa(band.get(0), pageMinX, pageSpan));
                if (leadDxa < 240) leadDxa = 0;
                final int bandTotalW = Math.max(2400, CONTENT_WIDTH_DXA - leadDxa);
                final int gapDxa = 240;
                final int totalGaps = gapDxa * (band.size() - 1);
                final int availDxa = Math.max(1200, bandTotalW - totalGaps);
                float sumW = 0.0f;
                for (DocLayoutBlock b : band) sumW += Math.max(0.15f, b.w());
                int[] colWidths = new int[band.size()];
                int usedDxa = 0;
                for (int c = 0; c < band.size(); c++) {
                    if (c == band.size() - 1) {
                        colWidths[c] = Math.max(800, availDxa - usedDxa);
                    } else {
                        colWidths[c] = Math.max(800, Math.round(availDxa * (Math.max(0.15f, band.get(c).w()) / sumW)));
                        usedDxa += colWidths[c];
                    }
                }

                xml.append("<w:tbl><w:tblPr>")
                        .append("<w:tblW w:w=\"").append(bandTotalW).append("\" w:type=\"dxa\"/>");
                if (leadDxa >= 240) {
                    xml.append("<w:tblInd w:w=\"").append(leadDxa).append("\" w:type=\"dxa\"/>");
                }
                xml.append("<w:tblLayout w:type=\"fixed\"/>")
                        .append("<w:tblBorders>")
                        .append("<w:top w:val=\"none\"/><w:left w:val=\"none\"/>")
                        .append("<w:bottom w:val=\"none\"/><w:right w:val=\"none\"/>")
                        .append("<w:insideH w:val=\"none\"/><w:insideV w:val=\"none\"/>")
                        .append("</w:tblBorders>")
                        .append("<w:tblCellMar><w:top w:w=\"0\" w:type=\"dxa\"/><w:left w:w=\"0\" w:type=\"dxa\"/>")
                        .append("<w:bottom w:w=\"0\" w:type=\"dxa\"/><w:right w:w=\"0\" w:type=\"dxa\"/></w:tblCellMar>")
                        .append("</w:tblPr><w:tblGrid>");
                for (int c = 0; c < band.size(); c++) {
                    xml.append("<w:gridCol w:w=\"").append(colWidths[c]).append("\"/>");
                    if (c + 1 < band.size()) xml.append("<w:gridCol w:w=\"").append(gapDxa).append("\"/>");
                }
                xml.append("</w:tblGrid><w:tr><w:trPr><w:cantSplit/></w:trPr>");
                for (int c = 0; c < band.size(); c++) {
                    DocLayoutBlock colB = band.get(c);
                    xml.append("<w:tc><w:tcPr><w:tcW w:w=\"").append(colWidths[c]).append("\" w:type=\"dxa\"/><w:vAlign w:val=\"top\"/></w:tcPr>");
                    int beforeLen = xml.length();
                    String prep = preparePreservingHtmlTables(colB.rawBody);
                    appendDocumentBlocks(xml, prep, colWidths[c], computeDocAlign(colB, pageMinX, pageMaxX, pageSpan, pageCenter), 0);
                    if (xml.length() == beforeLen) xml.append("<w:p/>");
                    xml.append("</w:tc>");
                    if (c + 1 < band.size()) {
                        xml.append("<w:tc><w:tcPr><w:tcW w:w=\"").append(gapDxa).append("\" w:type=\"dxa\"/></w:tcPr><w:p/></w:tc>");
                    }
                }
                xml.append("</w:tr></w:tbl><w:p><w:pPr><w:spacing w:before=\"0\" w:after=\"60\"/></w:pPr></w:p>");
            } else {
                String prep = preparePreservingHtmlTables(first.rawBody);
                String jc = computeDocAlign(first, pageMinX, pageMaxX, pageSpan, pageCenter);
                int indentDxa = (jc == null) ? computeIndentDxa(first, pageMinX, pageSpan) : 0;
                appendDocumentBlocks(xml, prep, CONTENT_WIDTH_DXA, jc, indentDxa);
            }
            i = j;
        }
    }

    private static String preparePreservingHtmlTables(String raw) {
        if (raw == null || raw.isEmpty()) return "";
        String t = raw.replace("\r\n", "\n").replace("\r", "\n");
        t = t.replaceAll("(?s)<think>.*?</think>", "").trim();
        t = BBOX_TAG_PAT.matcher(t).replaceAll("");
        t = MarkdownRenderer.normalizeMarkdownText(t);

        Matcher mathM = MATH_PAT.matcher(t);
        StringBuffer mathSb = new StringBuffer();
        while (mathM.find()) {
            String tok = mathM.group(1);
            String inner = (tok.startsWith("$$") || tok.startsWith("\\[") || tok.startsWith("\\("))
                    ? tok.substring(2, tok.length() - 2)
                    : tok.substring(1, tok.length() - 1);
            mathM.appendReplacement(mathSb, Matcher.quoteReplacement(MarkdownRenderer.prettifyLatex(inner)));
        }
        mathM.appendTail(mathSb);
        return mathSb.toString();
    }

    private static void appendDocumentBlocks(StringBuilder xml, String text, int tableWidthDxa, String jc) {
        appendDocumentBlocks(xml, text, tableWidthDxa, jc, 0);
    }

    private static void appendDocumentBlocks(StringBuilder xml, String text, int tableWidthDxa, String jc, int indentDxa) {
        Matcher hm = HTML_TABLE_PAT.matcher(text);
        int last = 0;
        while (hm.find()) {
            if (hm.start() > last) {
                appendMarkdownSegment(xml, text.substring(last, hm.start()), tableWidthDxa, jc, indentDxa);
            }
            List<List<DocCell>> rows = parseHtmlTableRows(hm.group(1));
            if (!rows.isEmpty()) {
                appendWordTable(xml, rows, tableWidthDxa);
            }
            last = hm.end();
        }
        if (last < text.length()) {
            appendMarkdownSegment(xml, text.substring(last), tableWidthDxa, jc, indentDxa);
        }
    }

    private static void appendMarkdownSegment(StringBuilder xml, String segment, int tableWidthDxa, String jc, int indentDxa) {
        String[] lines = segment.split("\\r?\\n", -1);
        int i = 0;
        while (i < lines.length) {
            String rawLine = lines[i];
            String trimmed = rawLine.trim();

            if (trimmed.isEmpty()) {
                i++;
                continue;
            }
            if (PAGE_BREAK_PAT.matcher(trimmed).matches()) {
                xml.append("<w:p><w:r><w:br w:type=\"page\"/></w:r></w:p>");
                i++;
                continue;
            }
            if (trimmed.startsWith("```")) {
                i++;
                StringBuilder code = new StringBuilder();
                while (i < lines.length && !lines[i].trim().startsWith("```")) {
                    if (code.length() > 0) code.append('\n');
                    code.append(lines[i]);
                    i++;
                }
                if (i < lines.length && lines[i].trim().startsWith("```")) i++;
                appendCodeParagraph(xml, code.toString());
                continue;
            }
            if (isPipeTableLine(trimmed)) {
                int j = i;
                List<String> pipeLines = new ArrayList<>();
                while (j < lines.length && isPipeTableLine(lines[j].trim())) {
                    pipeLines.add(lines[j].trim());
                    j++;
                }
                List<List<DocCell>> rows = parsePipeTableRows(pipeLines);
                if (!rows.isEmpty()) {
                    appendWordTable(xml, rows, tableWidthDxa);
                    i = j;
                    continue;
                }
            }
            if (trimmed.matches("^[-*_]{3,}$")) {
                xml.append("<w:p><w:pPr><w:pBdr><w:bottom w:val=\"single\" w:sz=\"6\" w:space=\"4\" w:color=\"CBD5E1\"/></w:pBdr>")
                        .append("<w:spacing w:before=\"80\" w:after=\"120\"/></w:pPr></w:p>");
                i++;
                continue;
            }
            if (trimmed.startsWith("#")) {
                int h = 0;
                while (h < trimmed.length() && h < 6 && trimmed.charAt(h) == '#') h++;
                if (h >= 1 && h <= 6 && h < trimmed.length()) {
                    String hText = cleanTagsAndEntities(trimmed.substring(h).trim());
                    if (!hText.isEmpty()) {
                        appendHeadingParagraph(xml, h, hText, jc, indentDxa);
                        i++;
                        continue;
                    }
                }
            }
            if (trimmed.startsWith("> ")) {
                StringBuilder quote = new StringBuilder(cleanTagsAndEntities(trimmed.substring(2).trim()));
                i++;
                while (i < lines.length && lines[i].trim().startsWith("> ")) {
                    quote.append('\n').append(cleanTagsAndEntities(lines[i].trim().substring(2).trim()));
                    i++;
                }
                appendQuoteParagraph(xml, quote.toString());
                continue;
            }
            if (trimmed.startsWith("- ") || trimmed.startsWith("* ") || trimmed.startsWith("+ ") || trimmed.startsWith("• ")) {
                String item = cleanTagsAndEntities(trimmed.substring(2).trim());
                appendListParagraph(xml, "• ", item, false, indentDxa);
                i++;
                continue;
            }
            Matcher om = ORDERED_PREFIX_PAT.matcher(trimmed);
            if (om.matches()) {
                appendListParagraph(xml, om.group(1) + " ", cleanTagsAndEntities(om.group(2).trim()), true, indentDxa);
                i++;
                continue;
            }

            // Regular prose paragraph: preserve intentional line breaks while grouping non-empty lines until block boundary
            StringBuilder para = new StringBuilder(cleanTagsAndEntities(trimmed));
            i++;
            while (i < lines.length) {
                String nxt = lines[i].trim();
                if (nxt.isEmpty() || PAGE_BREAK_PAT.matcher(nxt).matches() || nxt.startsWith("#")
                        || nxt.startsWith("```") || nxt.startsWith("> ") || nxt.startsWith("- ")
                        || nxt.startsWith("* ") || nxt.startsWith("+ ") || nxt.startsWith("• ")
                        || nxt.matches("^[-*_]{3,}$") || isPipeTableLine(nxt)
                        || ORDERED_PREFIX_PAT.matcher(nxt).matches()) {
                    break;
                }
                para.append('\n').append(cleanTagsAndEntities(nxt));
                i++;
            }
            appendProseParagraph(xml, para.toString(), jc, indentDxa);
        }
    }

    private static void appendHeadingParagraph(StringBuilder xml, int level, String text, String jc, int indentDxa) {
        int hStyle = Math.max(1, Math.min(3, level));
        int sz = (level == 1) ? 32 : (level == 2 ? 28 : (level == 3 ? 25 : 23));
        xml.append("<w:p><w:pPr><w:pStyle w:val=\"Heading").append(hStyle).append("\"/><w:keepNext/>");
        if (jc != null) {
            xml.append("<w:jc w:val=\"").append(jc).append("\"/>");
        } else if (indentDxa >= 240) {
            xml.append("<w:ind w:left=\"").append(indentDxa).append("\"/>");
        }
        if (level <= 2 && jc == null && indentDxa < 240) {
            xml.append("<w:pBdr><w:bottom w:val=\"single\" w:sz=\"4\" w:space=\"4\" w:color=\"E2E8F0\"/></w:pBdr>");
        }
        xml.append("<w:spacing w:before=\"").append(level == 1 ? 140 : 120)
                .append("\" w:after=\"").append(level <= 2 ? 80 : 60).append("\"/></w:pPr>");
        appendInlineRuns(xml, stripMarkdownMarkersOnly(text), sz, true, "0F172A", false);
        xml.append("</w:p>");
    }

    private static void appendQuoteParagraph(StringBuilder xml, String text) {
        xml.append("<w:p><w:pPr>")
                .append("<w:shd w:val=\"clear\" w:color=\"auto\" w:fill=\"F8FAFC\"/>")
                .append("<w:pBdr><w:left w:val=\"single\" w:sz=\"18\" w:space=\"10\" w:color=\"10B981\"/></w:pBdr>")
                .append("<w:ind w:left=\"320\" w:right=\"160\"/>")
                .append("<w:spacing w:before=\"80\" w:after=\"120\"/>")
                .append("</w:pPr>");
        appendInlineRuns(xml, text, 21, false, "334155", false);
        xml.append("</w:p>");
    }

    private static void appendCodeParagraph(StringBuilder xml, String code) {
        xml.append("<w:p><w:pPr>")
                .append("<w:shd w:val=\"clear\" w:color=\"auto\" w:fill=\"F1F5F9\"/>")
                .append("<w:pBdr><w:left w:val=\"single\" w:sz=\"6\" w:space=\"8\" w:color=\"CBD5E1\"/></w:pBdr>")
                .append("<w:ind w:left=\"200\" w:right=\"200\"/>")
                .append("<w:spacing w:before=\"80\" w:after=\"120\"/>")
                .append("</w:pPr>");
        appendRunXml(xml, code, 20, false, false, true, "0F172A");
        xml.append("</w:p>");
    }

    private static void appendListParagraph(StringBuilder xml, String prefix, String body, boolean boldPrefix, int indentDxa) {
        int listLeft = 420 + Math.max(0, indentDxa);
        xml.append("<w:p><w:pPr>")
                .append("<w:ind w:left=\"").append(listLeft).append("\" w:hanging=\"240\"/>")
                .append("<w:spacing w:before=\"20\" w:after=\"80\" w:line=\"276\" w:lineRule=\"auto\"/>")
                .append("</w:pPr>");
        appendRunXml(xml, prefix, 22, boldPrefix, false, false, "0F172A");
        appendInlineRuns(xml, body, 22, false, "0F172A", false);
        xml.append("</w:p>");
    }

    private static void appendTabRowParagraph(StringBuilder xml, String rawBody, float pageMinX, float pageSpan) {
        List<Float> segX = new ArrayList<>();
        List<String> segText = new ArrayList<>();
        Matcher tm = TABSEG_PAT.matcher(rawBody);
        List<int[]> spans = new ArrayList<>();
        List<Float> xs = new ArrayList<>();
        while (tm.find()) {
            spans.add(new int[]{tm.start(), tm.end()});
            try {
                xs.add(Float.parseFloat(tm.group(1)));
            } catch (Exception ignored) {
                xs.add(pageMinX);
            }
        }
        if (spans.isEmpty()) {
            appendProseParagraph(xml, cleanTagsAndEntities(preparePreservingHtmlTables(rawBody)), null, 0);
            return;
        }
        for (int k = 0; k < spans.size(); k++) {
            int start = spans.get(k)[1];
            int end = (k + 1 < spans.size()) ? spans.get(k + 1)[0] : rawBody.length();
            String chunk = rawBody.substring(start, end).replace("\t", " ").trim();
            String cleaned = cleanTagsAndEntities(preparePreservingHtmlTables(chunk));
            if (cleaned.isEmpty() && k + 1 < spans.size()) continue;
            segX.add(xs.get(k));
            segText.add(cleaned);
        }
        if (segText.isEmpty()) return;

        int[] posDxa = new int[segX.size()];
        for (int k = 0; k < segX.size(); k++) {
            float ratio = (segX.get(k) - pageMinX) / pageSpan;
            if (ratio < 0.035f) ratio = 0.0f;
            if (ratio > 0.85f) ratio = 0.85f;
            int p = Math.round(ratio * CONTENT_WIDTH_DXA);
            if (k > 0) {
                p = Math.max(posDxa[k - 1] + 420, p);
                p = Math.min(CONTENT_WIDTH_DXA - 120, p);
            }
            posDxa[k] = p;
        }

        xml.append("<w:p><w:pPr>");
        if (posDxa[0] >= 240) {
            xml.append("<w:ind w:left=\"").append(posDxa[0]).append("\"/>");
        }
        if (segX.size() > 1) {
            xml.append("<w:tabs>");
            for (int k = 1; k < segX.size(); k++) {
                xml.append("<w:tab w:val=\"left\" w:pos=\"").append(posDxa[k]).append("\"/>");
            }
            xml.append("</w:tabs>");
        }
        xml.append("<w:spacing w:before=\"15\" w:after=\"65\" w:line=\"264\" w:lineRule=\"auto\"/></w:pPr>");
        for (int k = 0; k < segText.size(); k++) {
            if (k > 0) xml.append("<w:r><w:tab/></w:r>");
            appendInlineRuns(xml, segText.get(k), 21, false, "0F172A", false);
        }
        xml.append("</w:p>");
    }

    private static void appendCalloutParagraph(StringBuilder xml, String body) {
        String text = cleanTagsAndEntities(body);
        if (text.isEmpty()) return;
        xml.append("<w:p><w:pPr>")
                .append("<w:shd w:val=\"clear\" w:color=\"auto\" w:fill=\"F8FAFC\"/>")
                .append("<w:pBdr>")
                .append("<w:top w:val=\"single\" w:sz=\"6\" w:space=\"6\" w:color=\"94A3B8\"/>")
                .append("<w:left w:val=\"single\" w:sz=\"6\" w:space=\"10\" w:color=\"94A3B8\"/>")
                .append("<w:bottom w:val=\"single\" w:sz=\"6\" w:space=\"6\" w:color=\"94A3B8\"/>")
                .append("<w:right w:val=\"single\" w:sz=\"6\" w:space=\"10\" w:color=\"94A3B8\"/>")
                .append("</w:pBdr>")
                .append("<w:ind w:left=\"220\" w:right=\"220\"/>")
                .append("<w:spacing w:before=\"80\" w:after=\"110\" w:line=\"264\" w:lineRule=\"auto\"/>")
                .append("</w:pPr>");
        appendInlineRuns(xml, text, 21, false, "0F172A", false);
        xml.append("</w:p>");
    }

    private static void appendProseParagraph(StringBuilder xml, String text, String jc, int indentDxa) {
        if (text == null || text.isEmpty()) return;
        String[] pLines = text.split("\n", -1);
        for (int k = 0; k < pLines.length; k++) {
            String line = pLines[k];
            if (line.isEmpty()) continue;
            boolean isLast = (k == pLines.length - 1);
            int before = (k == 0) ? 15 : 0;
            int after = isLast ? 70 : 15;
            xml.append("<w:p><w:pPr>");
            if (jc != null) {
                xml.append("<w:jc w:val=\"").append(jc).append("\"/>");
            } else if (indentDxa >= 240) {
                xml.append("<w:ind w:left=\"").append(indentDxa).append("\"/>");
            }
            xml.append("<w:spacing w:before=\"").append(before)
                    .append("\" w:after=\"").append(after)
                    .append("\" w:line=\"264\" w:lineRule=\"auto\"/>")
                    .append("</w:pPr>");
            appendInlineRuns(xml, line, 21, false, "0F172A", false);
            xml.append("</w:p>");
        }
    }

    private static void appendWordTable(StringBuilder xml, List<List<DocCell>> rows, int tableWidthDxa) {
        int maxCols = 0;
        for (List<DocCell> r : rows) {
            int sum = 0;
            for (DocCell c : r) sum += c.colspan;
            if (sum > maxCols) maxCols = sum;
        }
        if (maxCols <= 0) return;

        // Simulate grid occupancy cleanly to account for both colspan and vertical rowspan continuations
        {
            java.util.List<int[]> simRem = new java.util.ArrayList<>();
            int simMaxCols = maxCols;
            for (int rIdx = 0; rIdx < rows.size(); rIdx++) {
                int[] curRem = (rIdx < simRem.size()) ? simRem.get(rIdx) : new int[0];
                int col = 0;
                for (DocCell cell : rows.get(rIdx)) {
                    while (col < curRem.length && curRem[col] > 0) col++;
                    int sp = cell.colspan;
                    int rs = cell.rowspan;
                    if (rs > 1) {
                        for (int rr = rIdx + 1; rr < Math.min(rows.size(), rIdx + rs); rr++) {
                            while (simRem.size() <= rr) simRem.add(new int[simMaxCols + 8]);
                            if (simRem.get(rr).length < col + sp) {
                                simRem.set(rr, java.util.Arrays.copyOf(simRem.get(rr), col + sp + 8));
                            }
                            for (int cc = col; cc < col + sp; cc++) simRem.get(rr)[cc] = 1;
                        }
                    }
                    col += sp;
                }
                while (col < curRem.length && curRem[col] > 0) col++;
                if (col > simMaxCols) simMaxCols = col;
            }
            maxCols = simMaxCols;
        }

        int safeTblW = Math.max(1200, tableWidthDxa);
        int colW = Math.max(360, safeTblW / maxCols);
        int fontSz = (maxCols >= 8) ? 14 : (maxCols >= 5 ? 17 : 19);
        int padLR = (maxCols >= 8) ? 45 : (maxCols >= 5 ? 65 : 90);
        int padTB = (maxCols >= 8) ? 45 : (maxCols >= 5 ? 55 : 65);

        xml.append("<w:tbl><w:tblPr>")
                .append("<w:tblW w:w=\"").append(safeTblW).append("\" w:type=\"dxa\"/>")
                .append("<w:tblLayout w:type=\"fixed\"/>")
                .append("<w:tblBorders>")
                .append("<w:top w:val=\"single\" w:sz=\"6\" w:space=\"0\" w:color=\"CBD5E1\"/>")
                .append("<w:left w:val=\"single\" w:sz=\"6\" w:space=\"0\" w:color=\"CBD5E1\"/>")
                .append("<w:bottom w:val=\"single\" w:sz=\"6\" w:space=\"0\" w:color=\"CBD5E1\"/>")
                .append("<w:right w:val=\"single\" w:sz=\"6\" w:space=\"0\" w:color=\"CBD5E1\"/>")
                .append("<w:insideH w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"E2E8F0\"/>")
                .append("<w:insideV w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"E2E8F0\"/>")
                .append("</w:tblBorders>")
                .append("<w:tblCellMar>")
                .append("<w:top w:w=\"").append(padTB).append("\" w:type=\"dxa\"/>")
                .append("<w:left w:w=\"").append(padLR).append("\" w:type=\"dxa\"/>")
                .append("<w:bottom w:w=\"").append(padTB).append("\" w:type=\"dxa\"/>")
                .append("<w:right w:w=\"").append(padLR).append("\" w:type=\"dxa\"/>")
                .append("</w:tblCellMar>")
                .append("</w:tblPr><w:tblGrid>");
        for (int c = 0; c < maxCols; c++) {
            int w = (c == maxCols - 1) ? (safeTblW - colW * (maxCols - 1)) : colW;
            xml.append("<w:gridCol w:w=\"").append(w).append("\"/>");
        }
        xml.append("</w:tblGrid>");

        int[] vRem = new int[maxCols];
        int[] vSpan = new int[maxCols];
        boolean[] vHdr = new boolean[maxCols];

        for (int rIdx = 0; rIdx < rows.size(); rIdx++) {
            List<DocCell> row = rows.get(rIdx);
            boolean anyHeader = false;
            for (DocCell dc : row) {
                if (dc.isHeader) {
                    anyHeader = true;
                    break;
                }
            }
            xml.append("<w:tr>");
            if (anyHeader) {
                xml.append("<w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>");
            } else {
                xml.append("<w:trPr><w:cantSplit/></w:trPr>");
            }
            int colUsed = 0;
            int cellIdx = 0;
            while (colUsed < maxCols && (cellIdx < row.size() || vRem[colUsed] > 0)) {
                if (vRem[colUsed] > 0) {
                    int sp = Math.min(Math.max(1, vSpan[colUsed]), maxCols - colUsed);
                    int cellW = colW * sp;
                    xml.append("<w:tc><w:tcPr>")
                            .append("<w:tcW w:w=\"").append(cellW).append("\" w:type=\"dxa\"/>");
                    if (sp > 1) xml.append("<w:gridSpan w:val=\"").append(sp).append("\"/>");
                    xml.append("<w:vMerge/>");
                    if (vHdr[colUsed]) xml.append("<w:shd w:val=\"clear\" w:color=\"auto\" w:fill=\"F1F5F9\"/>");
                    xml.append("</w:tcPr><w:p/></w:tc>");
                    for (int k = 0; k < sp; k++) {
                        vRem[colUsed + k]--;
                        if (vRem[colUsed + k] <= 0) {
                            vSpan[colUsed + k] = 0;
                            vHdr[colUsed + k] = false;
                        }
                    }
                    colUsed += sp;
                    continue;
                }

                DocCell cell = row.get(cellIdx++);
                int span = Math.min(cell.colspan, Math.max(1, maxCols - colUsed));
                int rs = Math.min(cell.rowspan, rows.size() - rIdx);
                int cellW = colW * span;
                xml.append("<w:tc><w:tcPr>")
                        .append("<w:tcW w:w=\"").append(cellW).append("\" w:type=\"dxa\"/>");
                if (span > 1) {
                    xml.append("<w:gridSpan w:val=\"").append(span).append("\"/>");
                }
                if (rs > 1) {
                    xml.append("<w:vMerge w:val=\"restart\"/>");
                    vSpan[colUsed] = span;
                    for (int k = 0; k < span; k++) {
                        vRem[colUsed + k] = rs - 1;
                        if (k > 0) vSpan[colUsed + k] = 0;
                        vHdr[colUsed + k] = cell.isHeader;
                    }
                }
                if (cell.isHeader) {
                    xml.append("<w:shd w:val=\"clear\" w:color=\"auto\" w:fill=\"F1F5F9\"/>");
                }
                xml.append("<w:vAlign w:val=\"center\"/>")
                        .append("</w:tcPr><w:p><w:pPr><w:spacing w:before=\"0\" w:after=\"0\" w:line=\"230\" w:lineRule=\"auto\"/></w:pPr>");
                appendInlineRuns(xml, cell.text, fontSz, cell.isHeader, "0F172A", false);
                xml.append("</w:p></w:tc>");
                colUsed += span;
            }
            while (colUsed < maxCols) {
                xml.append("<w:tc><w:tcPr><w:tcW w:w=\"").append(colW).append("\" w:type=\"dxa\"/></w:tcPr><w:p/></w:tc>");
                colUsed++;
            }
            xml.append("</w:tr>");
        }
        xml.append("</w:tbl><w:p><w:pPr><w:spacing w:before=\"0\" w:after=\"50\"/></w:pPr></w:p>");
    }

    private static List<List<DocCell>> parseHtmlTableRows(String tableInner) {
        List<List<DocCell>> rows = new ArrayList<>();
        Matcher rm = HTML_TR_PAT.matcher(tableInner);
        while (rm.find()) {
            List<DocCell> cells = new ArrayList<>();
            Matcher cm = HTML_CELL_PAT.matcher(rm.group(1));
            while (cm.find()) {
                String tag = cm.group(1).toLowerCase(Locale.US);
                String attrs = cm.group(2) != null ? cm.group(2) : "";
                int colspan = 1;
                int rowspan = 1;
                Matcher spanM = COLSPAN_PAT.matcher(attrs);
                if (spanM.find()) {
                    try {
                        colspan = Math.max(1, Math.min(20, Integer.parseInt(spanM.group(1))));
                    } catch (NumberFormatException ignored) {
                    }
                }
                Matcher rspanM = ROWSPAN_PAT.matcher(attrs);
                if (rspanM.find()) {
                    try {
                        rowspan = Math.max(1, Math.min(20, Integer.parseInt(rspanM.group(1))));
                    } catch (NumberFormatException ignored) {
                    }
                }
                String txt = cleanTagsAndEntities(cm.group(3));
                boolean isHdr = "th".equals(tag);
                cells.add(new DocCell(txt, colspan, rowspan, isHdr));
            }
            if (!cells.isEmpty()) rows.add(cells);
        }
        return rows;
    }

    private static boolean isPipeTableLine(String trimmed) {
        return trimmed.startsWith("|") && trimmed.endsWith("|") && trimmed.length() >= 3;
    }

    private static List<List<DocCell>> parsePipeTableRows(List<String> lines) {
        List<List<DocCell>> rows = new ArrayList<>();
        boolean sawSep = false;
        for (int i = 0; i < lines.size(); i++) {
            String line = lines.get(i).trim();
            if (PIPE_SEP_PAT.matcher(line).matches()) {
                sawSep = true;
                continue;
            }
            String inner = line.substring(1, line.length() - 1);
            String[] parts = inner.split("(?<!\\\\)\\|", -1);
            List<DocCell> cells = new ArrayList<>();
            boolean headerRow = rows.isEmpty() && lines.size() >= 2 && PIPE_SEP_PAT.matcher(lines.get(1).trim()).matches();
            for (String p : parts) {
                cells.add(new DocCell(cleanTagsAndEntities(p.trim()), 1, headerRow));
            }
            if (!cells.isEmpty()) rows.add(cells);
        }
        if (!sawSep && rows.size() < 2) {
            return new ArrayList<>();
        }
        return rows;
    }

    private static String formatPlainTable(List<List<DocCell>> rows) {
        if (rows.isEmpty()) return "";
        int maxCols = 0;
        for (List<DocCell> r : rows) {
            if (r.size() > maxCols) maxCols = r.size();
        }
        int[] widths = new int[maxCols];
        for (List<DocCell> r : rows) {
            for (int c = 0; c < r.size(); c++) {
                String s = stripInlineMarkdown(r.get(c).text).replace('\n', ' ');
                if (s.length() > widths[c]) widths[c] = Math.min(48, s.length());
            }
        }
        StringBuilder sb = new StringBuilder();
        for (int rIdx = 0; rIdx < rows.size(); rIdx++) {
            List<DocCell> row = rows.get(rIdx);
            for (int c = 0; c < row.size(); c++) {
                if (c > 0) sb.append("  |  ");
                String val = stripInlineMarkdown(row.get(c).text).replace('\n', ' ');
                sb.append(val);
                if (c + 1 < row.size() && val.length() < widths[c]) {
                    for (int k = val.length(); k < widths[c]; k++) sb.append(' ');
                }
            }
            sb.append('\n');
        }
        return sb.toString().trim();
    }

    private static void appendInlineRuns(
            StringBuilder xml, String rawText, int szHalfPt, boolean forceBold, String colorHex, boolean mono) {
        if (rawText == null || rawText.isEmpty()) return;
        Matcher fm = FRAC_PAT.matcher(rawText);
        if (fm.find()) {
            fm.reset();
            int last = 0;
            while (fm.find()) {
                if (fm.start() > last) {
                    appendInlineTextRuns(xml, rawText.substring(last, fm.start()), szHalfPt, forceBold, colorHex, mono);
                }
                appendOmmlFraction(xml, fm.group(1).trim(), fm.group(2).trim());
                last = fm.end();
            }
            if (last < rawText.length()) {
                appendInlineTextRuns(xml, rawText.substring(last), szHalfPt, forceBold, colorHex, mono);
            }
            return;
        }
        appendInlineTextRuns(xml, rawText, szHalfPt, forceBold, colorHex, mono);
    }

    private static void appendOmmlFraction(StringBuilder xml, String num, String den) {
        xml.append("<m:oMath><m:f>")
                .append("<m:num><m:r><m:rPr><m:sty m:val=\"p\"/></m:rPr><m:t xml:space=\"preserve\">")
                .append(xmlEscape(num))
                .append("</m:t></m:r></m:num>")
                .append("<m:den><m:r><m:rPr><m:sty m:val=\"p\"/></m:rPr><m:t xml:space=\"preserve\">")
                .append(xmlEscape(den))
                .append("</m:t></m:r></m:den>")
                .append("</m:f></m:oMath>");
    }

    private static void appendInlineTextRuns(
            StringBuilder xml, String rawText, int szHalfPt, boolean forceBold, String colorHex, boolean mono) {
        if (rawText == null || rawText.isEmpty()) return;
        String text = LINK_PAT.matcher(rawText).replaceAll("$1");
        text = MD_UNESCAPE_PAT.matcher(text).replaceAll("$1");
        int i = 0;
        int n = text.length();
        StringBuilder plain = new StringBuilder();

        while (i < n) {
            char c = text.charAt(i);
            if ((c == '*' || c == '_') && i + 1 < n && text.charAt(i + 1) == c) {
                String marker = c == '*' ? "**" : "__";
                int end = text.indexOf(marker, i + 2);
                if (end > i + 2) {
                    flushPlainRun(xml, plain, szHalfPt, forceBold, false, false, mono, colorHex);
                    appendRunXml(xml, text.substring(i + 2, end), szHalfPt, true, false, false, mono, colorHex);
                    i = end + 2;
                    continue;
                }
            }
            if (c == '~' && i + 1 < n && text.charAt(i + 1) == '~') {
                int end = text.indexOf("~~", i + 2);
                if (end > i + 2) {
                    flushPlainRun(xml, plain, szHalfPt, forceBold, false, false, mono, colorHex);
                    appendRunXml(xml, text.substring(i + 2, end), szHalfPt, forceBold, false, true, mono, colorHex);
                    i = end + 2;
                    continue;
                }
            }
            if (c == '*' || (c == '_' && (i == 0 || !Character.isLetterOrDigit(text.charAt(i - 1))))) {
                int end = text.indexOf(c, i + 1);
                if (end > i + 1 && !text.substring(i + 1, end).contains("\n")) {
                    flushPlainRun(xml, plain, szHalfPt, forceBold, false, false, mono, colorHex);
                    appendRunXml(xml, text.substring(i + 1, end), szHalfPt, forceBold, true, false, mono, colorHex);
                    i = end + 1;
                    continue;
                }
            }
            if (c == '`') {
                int end = text.indexOf('`', i + 1);
                if (end > i + 1) {
                    flushPlainRun(xml, plain, szHalfPt, forceBold, false, false, mono, colorHex);
                    appendRunXml(xml, text.substring(i + 1, end), Math.max(18, szHalfPt - 2), forceBold, false, false, true, colorHex);
                    i = end + 1;
                    continue;
                }
            }
            plain.append(c);
            i++;
        }
        flushPlainRun(xml, plain, szHalfPt, forceBold, false, false, mono, colorHex);
    }

    private static void flushPlainRun(
            StringBuilder xml, StringBuilder plain, int szHalfPt, boolean bold, boolean italic, boolean strike, boolean mono, String colorHex) {
        if (plain.length() == 0) return;
        appendRunXml(xml, plain.toString(), szHalfPt, bold, italic, strike, mono, colorHex);
        plain.setLength(0);
    }

    private static void appendRunXml(
            StringBuilder xml, String text, int szHalfPt, boolean bold, boolean italic, boolean mono, String colorHex) {
        appendRunXml(xml, text, szHalfPt, bold, italic, false, mono, colorHex);
    }

    private static void appendRunXml(
            StringBuilder xml, String text, int szHalfPt, boolean bold, boolean italic, boolean strike, boolean mono, String colorHex) {
        if (text == null || text.isEmpty()) return;
        String[] segs = text.split("\n", -1);
        for (int s = 0; s < segs.length; s++) {
            if (s > 0) xml.append("<w:r><w:br/></w:r>");
            if (segs[s].isEmpty()) continue;
            xml.append("<w:r><w:rPr>");
            if (mono) {
                xml.append("<w:rFonts w:ascii=\"Consolas\" w:hAnsi=\"Consolas\" w:cs=\"Sarabun\"/>");
            }
            if (bold) xml.append("<w:b/><w:bCs/>");
            if (italic) xml.append("<w:i/><w:iCs/>");
            if (strike) xml.append("<w:strike/>");
            xml.append("<w:sz w:val=\"").append(szHalfPt).append("\"/>")
                    .append("<w:szCs w:val=\"").append(szHalfPt).append("\"/>");
            if (colorHex != null) {
                xml.append("<w:color w:val=\"").append(colorHex).append("\"/>");
            }
            xml.append("</w:rPr><w:t xml:space=\"preserve\">")
                    .append(xmlEscape(segs[s]))
                    .append("</w:t></w:r>");
        }
    }

    private static String stripMarkdownMarkersOnly(String s) {
        if (s == null) return "";
        return s.replace("**", "").replace("`", "");
    }

    private static String stripInlineMarkdown(String s) {
        if (s == null || s.isEmpty()) return "";
        String t = cleanTagsAndEntities(s);
        t = LINK_PAT.matcher(t).replaceAll("$1");
        t = MD_UNESCAPE_PAT.matcher(t).replaceAll("$1");
        t = t.replace("**", "").replace("__", "").replace("`", "");
        t = t.replaceAll("(?<!\\S)\\*([^\\n*]+)\\*(?!\\S)", "$1");
        return t;
    }

    private static String cleanTagsAndEntities(String s) {
        if (s == null || s.isEmpty()) return "";
        String t = FRAC_PAT.matcher(s).replaceAll("\uE001$1\uE002$2\uE003");
        t = t.replaceAll("(?is)<br\\s*/?>", "\n");
        t = HTML_STRIP_PAT.matcher(t).replaceAll("");
        t = t.replace("&nbsp;", " ")
                .replace("&amp;", "&")
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&quot;", "\"")
                .replace("&#39;", "'")
                .replace("&apos;", "'");
        t = t.replaceAll("(?is)</?(?:td|th|tr|table|br)\\b[^>]*/?>", "");
        t = FRAC_SAFE_PAT.matcher(t).replaceAll("<frac>$1|$2</frac>");
        return t.trim();
    }

    private static String xmlEscape(String s) {
        StringBuilder sb = new StringBuilder(s.length() + 16);
        for (int i = 0; i < s.length(); i++) {
            char ch = s.charAt(i);
            if (ch == '&') sb.append("&amp;");
            else if (ch == '<') sb.append("&lt;");
            else if (ch == '>') sb.append("&gt;");
            else if (ch == '"') sb.append("&quot;");
            else if (ch == '\'') sb.append("&apos;");
            else if (ch == '\t' || ch == '\n' || ch == '\r' || ch >= 0x20) sb.append(ch);
        }
        return sb.toString();
    }

    private static void writeZipEntry(ZipOutputStream zos, String name, String content) throws IOException {
        zos.putNextEntry(new ZipEntry(name));
        zos.write(content.getBytes(StandardCharsets.UTF_8));
        zos.closeEntry();
    }
}

