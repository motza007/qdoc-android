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
 * Pure Java OOXML (.xlsx) spreadsheet exporter for scanned OCR tables and structured text.
 * Supports HTML <table> (with colspan) and Markdown pipe tables, falling back to non-empty lines.
 */
public final class OcrExcelExporter {

    private static final Pattern PAGE_BREAK_PAT = Pattern.compile("(?is)<!--\\s*PAGE_BREAK\\s*-->");
    private static final Pattern COMMENT_PAT = Pattern.compile("(?is)<!--.*?-->");
    private static final Pattern HTML_TABLE_PAT = Pattern.compile("(?is)<table\\b[^>]*>(.*?)</table>");
    private static final Pattern HTML_TR_PAT = Pattern.compile("(?is)<tr\\b[^>]*>(.*?)</tr>");
    private static final Pattern HTML_CELL_PAT = Pattern.compile("(?is)<(th|td)\\b([^>]*)>(.*?)</\\1>");
    private static final Pattern COLSPAN_PAT = Pattern.compile("(?is)\\bcolspan\\s*=\\s*[\"']?(\\d+)");
    private static final Pattern TAG_STRIP_PAT = Pattern.compile("(?is)</?[^>]+>");
    private static final Pattern PIPE_SEP_PAT = Pattern.compile("^\\|(?:\\s*:?-{2,}:?\\s*\\|)+\\s*$");
    private static final Pattern CLEAN_NUMBER_PAT = Pattern.compile("^-?(?:0|[1-9]\\d*)(?:\\.\\d+)?$");

    private static final class SheetRow {
        final List<String> cells;
        final boolean isHeader;

        SheetRow(List<String> cells, boolean isHeader) {
            this.cells = cells;
            this.isHeader = isHeader;
        }
    }

    private OcrExcelExporter() {}

    public static void writeXlsx(OutputStream out, String rawMarkdown) throws IOException {
        if (out == null) return;
        List<SheetRow> rows = extractRows(rawMarkdown);
        if (rows.isEmpty()) {
            List<String> empty = new ArrayList<>();
            empty.add("");
            rows.add(new SheetRow(empty, false));
        }

        int maxCols = 1;
        for (SheetRow r : rows) {
            if (r.cells.size() > maxCols) maxCols = r.cells.size();
        }
        int[] colWidths = new int[maxCols];
        for (int c = 0; c < maxCols; c++) colWidths[c] = 12;
        for (SheetRow r : rows) {
            for (int c = 0; c < r.cells.size(); c++) {
                String v = r.cells.get(c);
                int w = Math.min(48, Math.max(10, v.length() + 4));
                if (w > colWidths[c]) colWidths[c] = w;
            }
        }

        ZipOutputStream zos = new ZipOutputStream(out);

        writeZip(zos, "[Content_Types].xml",
                "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
                        + "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">"
                        + "<Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>"
                        + "<Default Extension=\"xml\" ContentType=\"application/xml\"/>"
                        + "<Override PartName=\"/xl/workbook.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml\"/>"
                        + "<Override PartName=\"/xl/worksheets/sheet1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml\"/>"
                        + "<Override PartName=\"/xl/styles.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml\"/>"
                        + "</Types>");

        writeZip(zos, "_rels/.rels",
                "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
                        + "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">"
                        + "<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" Target=\"xl/workbook.xml\"/>"
                        + "</Relationships>");

        writeZip(zos, "xl/_rels/workbook.xml.rels",
                "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
                        + "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">"
                        + "<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet\" Target=\"worksheets/sheet1.xml\"/>"
                        + "<Relationship Id=\"rId2\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles\" Target=\"styles.xml\"/>"
                        + "</Relationships>");

        writeZip(zos, "xl/workbook.xml",
                "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
                        + "<workbook xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\""
                        + " xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\">"
                        + "<sheets><sheet name=\"OCR_Table\" sheetId=\"1\" r:id=\"rId1\"/></sheets>"
                        + "</workbook>");

        writeZip(zos, "xl/styles.xml",
                "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
                        + "<styleSheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\">"
                        + "<fonts count=\"2\">"
                        + "<font><sz val=\"11\"/><name val=\"Sarabun\"/><color rgb=\"FF0F172A\"/></font>"
                        + "<font><b/><sz val=\"11\"/><name val=\"Sarabun\"/><color rgb=\"FF0F172A\"/></font>"
                        + "</fonts>"
                        + "<fills count=\"3\">"
                        + "<fill><patternFill patternType=\"none\"/></fill>"
                        + "<fill><patternFill patternType=\"gray125\"/></fill>"
                        + "<fill><patternFill patternType=\"solid\"><fgColor rgb=\"FFEFF6FF\"/></patternFill></fill>"
                        + "</fills>"
                        + "<borders count=\"2\">"
                        + "<border><left/><right/><top/><bottom/><diagonal/></border>"
                        + "<border>"
                        + "<left style=\"thin\"><color rgb=\"FFCBD5E1\"/></left>"
                        + "<right style=\"thin\"><color rgb=\"FFCBD5E1\"/></right>"
                        + "<top style=\"thin\"><color rgb=\"FFCBD5E1\"/></top>"
                        + "<bottom style=\"thin\"><color rgb=\"FFCBD5E1\"/></bottom>"
                        + "<diagonal/>"
                        + "</border>"
                        + "</borders>"
                        + "<cellStyleXfs count=\"1\"><xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"0\"/></cellStyleXfs>"
                        + "<cellXfs count=\"3\">"
                        + "<xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"0\" xfId=\"0\"/>"
                        + "<xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"1\" xfId=\"0\" applyBorder=\"1\" applyAlignment=\"1\"><alignment wrapText=\"1\" vertical=\"center\"/></xf>"
                        + "<xf numFmtId=\"0\" fontId=\"1\" fillId=\"2\" borderId=\"1\" xfId=\"0\" applyFont=\"1\" applyFill=\"1\" applyBorder=\"1\" applyAlignment=\"1\"><alignment wrapText=\"1\" vertical=\"center\"/></xf>"
                        + "</cellXfs>"
                        + "</styleSheet>");

        StringBuilder sheet = new StringBuilder();
        sheet.append("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>")
                .append("<worksheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\">")
                .append("<cols>");
        for (int c = 0; c < maxCols; c++) {
            sheet.append(String.format(Locale.US,
                    "<col min=\"%d\" max=\"%d\" width=\"%d\" customWidth=\"1\"/>",
                    c + 1, c + 1, colWidths[c]));
        }
        sheet.append("</cols><sheetData>");

        for (int rIdx = 0; rIdx < rows.size(); rIdx++) {
            SheetRow r = rows.get(rIdx);
            int excelRow = rIdx + 1;
            int styleIdx = r.isHeader ? 2 : 1;
            sheet.append("<row r=\"").append(excelRow).append("\">");
            for (int cIdx = 0; cIdx < r.cells.size(); cIdx++) {
                String ref = colLetter(cIdx) + excelRow;
                String val = r.cells.get(cIdx) != null ? r.cells.get(cIdx).trim() : "";
                if (!val.isEmpty() && !r.isHeader && isPlainNumeric(val)) {
                    String normalized = val.replace(",", "");
                    sheet.append("<c r=\"").append(ref).append("\" s=\"").append(styleIdx).append("\">")
                            .append("<v>").append(normalized).append("</v></c>");
                } else {
                    sheet.append("<c r=\"").append(ref).append("\" s=\"").append(styleIdx).append("\" t=\"inlineStr\">")
                            .append("<is><t xml:space=\"preserve\">").append(escapeXml(val)).append("</t></is></c>");
                }
            }
            sheet.append("</row>");
        }
        sheet.append("</sheetData></worksheet>");

        writeZip(zos, "xl/worksheets/sheet1.xml", sheet.toString());
        zos.finish();
        zos.flush();
    }

    private static boolean isPlainNumeric(String s) {
        String clean = s.replace(",", "").trim();
        if (clean.length() > 15) return false;
        if (clean.startsWith("0") && clean.length() > 1 && clean.charAt(1) != '.') {
            return false; // Keep IDs / phone numbers like 0812345678 as text
        }
        return CLEAN_NUMBER_PAT.matcher(clean).matches();
    }

    private static List<SheetRow> extractRows(String raw) {
        List<SheetRow> rows = new ArrayList<>();
        if (raw == null || raw.trim().isEmpty()) return rows;
        String cleaned = PAGE_BREAK_PAT.matcher(raw).replaceAll("\n");
        cleaned = COMMENT_PAT.matcher(cleaned).replaceAll("");

        // 1) Parse all HTML tables and interleaved pipe/text sections in order
        Matcher tm = HTML_TABLE_PAT.matcher(cleaned);
        int pos = 0;
        boolean foundTable = false;
        while (tm.find()) {
            String before = cleaned.substring(pos, tm.start());
            extractPipeOrText(before, rows, true);
            parseHtmlTable(tm.group(1), rows);
            foundTable = true;
            pos = tm.end();
        }
        String tail = cleaned.substring(pos);
        if (foundTable) {
            extractPipeOrText(tail, rows, true);
        } else {
            extractPipeOrText(cleaned, rows, false);
        }

        // If HTML table extraction found nothing and Markdown fallback had nothing, split non-empty lines
        if (rows.isEmpty()) {
            String[] lines = cleaned.split("\\r?\\n");
            for (String line : lines) {
                String t = cleanText(line);
                if (!t.isEmpty()) {
                    List<String> one = new ArrayList<>();
                    one.add(t);
                    rows.add(new SheetRow(one, false));
                }
            }
        }
        return rows;
    }

    private static void parseHtmlTable(String body, List<SheetRow> out) {
        if (!out.isEmpty()) {
            out.add(new SheetRow(new ArrayList<>(), false));
        }
        Matcher rm = HTML_TR_PAT.matcher(body);
        boolean firstRow = true;
        while (rm.find()) {
            String tr = rm.group(1);
            Matcher cm = HTML_CELL_PAT.matcher(tr);
            List<String> cells = new ArrayList<>();
            boolean hasTh = false;
            while (cm.find()) {
                String tag = cm.group(1);
                String attrs = cm.group(2);
                String cellTxt = cleanText(cm.group(3));
                if ("th".equalsIgnoreCase(tag)) hasTh = true;
                int colspan = 1;
                Matcher spanM = COLSPAN_PAT.matcher(attrs != null ? attrs : "");
                if (spanM.find()) {
                    try {
                        colspan = Math.max(1, Math.min(20, Integer.parseInt(spanM.group(1))));
                    } catch (NumberFormatException ignored) {}
                }
                cells.add(cellTxt);
                for (int s = 1; s < colspan; s++) cells.add("");
            }
            if (!cells.isEmpty()) {
                out.add(new SheetRow(cells, firstRow || hasTh));
                firstRow = false;
            }
        }
    }

    private static void extractPipeOrText(String segment, List<SheetRow> out, boolean onlyPipeTables) {
        if (segment == null || segment.trim().isEmpty()) return;
        String[] lines = segment.split("\\r?\\n");
        boolean inPipe = false;
        boolean pipeHeaderPending = false;
        for (String rawLine : lines) {
            String t = rawLine.trim();
            if (t.isEmpty()) {
                inPipe = false;
                continue;
            }
            if (t.startsWith("|") && t.endsWith("|") && t.length() > 2) {
                if (PIPE_SEP_PAT.matcher(t).matches()) {
                    if (!out.isEmpty() && pipeHeaderPending) {
                        SheetRow prev = out.get(out.size() - 1);
                        out.set(out.size() - 1, new SheetRow(prev.cells, true));
                    }
                    pipeHeaderPending = false;
                    inPipe = true;
                    continue;
                }
                if (!inPipe && !out.isEmpty()) {
                    out.add(new SheetRow(new ArrayList<>(), false));
                }
                String inner = t.substring(1, t.length() - 1);
                String[] parts = inner.split("\\|", -1);
                List<String> cells = new ArrayList<>(parts.length);
                for (String p : parts) {
                    cells.add(cleanText(p));
                }
                out.add(new SheetRow(cells, false));
                pipeHeaderPending = !inPipe;
                inPipe = true;
            } else {
                inPipe = false;
                pipeHeaderPending = false;
                if (!onlyPipeTables) {
                    String plain = cleanText(t);
                    if (!plain.isEmpty()) {
                        List<String> single = new ArrayList<>();
                        single.add(plain);
                        out.add(new SheetRow(single, false));
                    }
                }
            }
        }
    }

    private static String cleanText(String s) {
        if (s == null) return "";
        String t = s.replaceAll("(?is)<br\\s*/?>", " ");
        t = TAG_STRIP_PAT.matcher(t).replaceAll(" ");
        t = t.replace("&nbsp;", " ")
                .replace("&amp;", "&")
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&quot;", "\"")
                .replace("&#39;", "'");
        t = t.replaceAll("^#{1,6}\\s+", "");
        t = t.replaceAll("\\s+", " ").trim();
        return t;
    }

    private static String colLetter(int zeroIndex) {
        StringBuilder sb = new StringBuilder();
        int n = zeroIndex;
        while (n >= 0) {
            sb.insert(0, (char) ('A' + (n % 26)));
            n = (n / 26) - 1;
        }
        return sb.toString();
    }

    private static String escapeXml(String s) {
        if (s == null) return "";
        StringBuilder sb = new StringBuilder(s.length() + 16);
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c < 0x20 && c != '\t' && c != '\n' && c != '\r') continue;
            if (c == '&') sb.append("&amp;");
            else if (c == '<') sb.append("&lt;");
            else if (c == '>') sb.append("&gt;");
            else if (c == '"') sb.append("&quot;");
            else if (c == '\'') sb.append("&apos;");
            else sb.append(c);
        }
        return sb.toString();
    }

    private static void writeZip(ZipOutputStream zos, String name, String content) throws IOException {
        zos.putNextEntry(new ZipEntry(name));
        zos.write(content.getBytes(StandardCharsets.UTF_8));
        zos.closeEntry();
    }
}
