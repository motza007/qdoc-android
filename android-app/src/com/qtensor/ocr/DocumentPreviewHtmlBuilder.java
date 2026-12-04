package com.qtensor.ocr;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Converts BBOX-annotated OCR Markdown + HTML tables into a crisp, 100%-offline
 * A4 fit-to-screen zoomable HTML document mirroring the original page layout.
 */
public final class DocumentPreviewHtmlBuilder {

    private static final Pattern PAGE_BREAK_PAT =
            Pattern.compile("(?is)<!--\\s*PAGE_BREAK\\s*-->");
    private static final Pattern BBOX_TAG_PAT =
            Pattern.compile("(?is)<!--\\s*BBOX:([0-9.]+),([0-9.]+),([0-9.]+),([0-9.]+),([^>]*?)\\s*-->");
    private static final Pattern TABSEG_PAT =
            Pattern.compile("(?is)<!--\\s*TABSEG:([0-9.]+)\\s*-->");
    private static final Pattern FRAC_PAT =
            Pattern.compile("(?is)<frac>(.*?)\\|(.*?)</frac>");
    private static final Pattern HTML_TABLE_PAT =
            Pattern.compile("(?is)<table\\b[^>]*>.*?</table>");
    private static final Pattern PIPE_SEP_PAT =
            Pattern.compile("^\\|(?:\\s*:?-{2,}:?\\s*\\|)+\\s*$");

    private static final class LayoutBlock {
        final float x1, y1, x2, y2;
        final String cls;
        final String body;

        LayoutBlock(float x1, float y1, float x2, float y2, String cls, String body) {
            this.x1 = x1;
            this.y1 = y1;
            this.x2 = x2;
            this.y2 = y2;
            this.cls = cls;
            this.body = body;
        }

        float w() { return Math.max(0.05f, x2 - x1); }
        float h() { return Math.max(0.01f, y2 - y1); }
    }

    private DocumentPreviewHtmlBuilder() {}

    public static String buildA4Html(String rawMarkdown) {
        StringBuilder doc = new StringBuilder();
        doc.append("<!DOCTYPE html><html><head><meta charset=\"utf-8\">")
                .append("<meta name=\"viewport\" content=\"width=818, minimum-scale=0.1, maximum-scale=6.0, user-scalable=yes\">")
                .append("<style>")
                .append("html,body{margin:0;padding:8px 0;background:#E2E8F0;color:#0F172A;")
                .append("font-family:'Noto Sans Thai','Sarabun','Roboto',sans-serif;line-height:1.45;-webkit-text-size-adjust:100%;}")
                .append(".page{width:794px;min-height:1040px;box-sizing:border-box;background:#FFFFFF;")
                .append("margin:0 auto 14px auto;padding:38px 42px;border-radius:6px;")
                .append("box-shadow:0 3px 14px rgba(15,23,42,0.14);overflow:hidden;}")
                .append(".page-tag{font-size:12px;font-weight:700;color:#64748B;text-align:right;")
                .append("border-bottom:1px solid #E2E8F0;padding-bottom:6px;margin:0 0 14px 0;}")
                .append(".band{display:flex;gap:18px;align-items:flex-start;width:100%;margin-bottom:8px;}")
                .append(".col{min-width:0;}")
                .append(".tabrow{display:flex;align-items:baseline;flex-wrap:nowrap;width:100%;margin:0 0 6px 0;font-size:14px;box-sizing:border-box;}")
                .append(".tabseg{min-width:0;white-space:pre-wrap;word-break:break-word;}")
                .append(".callout{border:1.2px solid #94A3B8;border-radius:8px;background:#F8FAFC;padding:9px 14px;margin:8px 0 10px 0;font-size:14px;white-space:pre-line;word-break:break-word;}")
                .append(".frac{display:inline-flex;flex-direction:column;align-items:center;vertical-align:middle;margin:0 3px;line-height:1.15;font-size:0.92em;}")
                .append(".frac .num{border-bottom:1.2px solid #0F172A;padding:0 3px 1px 3px;}")
                .append(".frac .den{padding:1px 3px 0 3px;}")
                .append("h1{font-size:21px;line-height:1.3;margin:6px 0 10px 0;font-weight:700;color:#0F172A;}")
                .append("h2{font-size:17px;line-height:1.35;margin:6px 0 8px 0;font-weight:700;color:#0F172A;}")
                .append("h3{font-size:15px;line-height:1.35;margin:4px 0 6px 0;font-weight:700;color:#1E293B;}")
                .append("p{font-size:14px;margin:0 0 8px 0;white-space:pre-line;word-break:break-word;}")
                .append("ul{margin:4px 0 8px 20px;padding:0;font-size:14px;}")
                .append("li{margin:2px 0;word-break:break-word;}")
                .append("table{width:100%;border-collapse:collapse;margin:4px 0 10px 0;font-size:12.5px;table-layout:auto;}")
                .append("th,td{border:1px solid #94A3B8;padding:5px 7px;vertical-align:middle;text-align:left;word-break:break-word;}")
                .append("th{background:#F1F5F9;color:#0F172A;font-weight:700;}")
                .append("tr:nth-child(even) td{background:#F8FAFC;}")
                .append(".tc{text-align:center;}.tr{text-align:right;}")
                .append("</style></head><body>");

        if (rawMarkdown == null || rawMarkdown.trim().isEmpty()) {
            doc.append("<div class=\"page\"><p>ยังไม่มีข้อมูลเอกสาร</p></div></body></html>");
            return doc.toString();
        }

        String[] pages = PAGE_BREAK_PAT.split(rawMarkdown);
        for (String pageRaw : pages) {
            String trimmedPage = pageRaw.trim();
            if (trimmedPage.isEmpty()) continue;
            doc.append("<div class=\"page\">");
            appendPageBody(doc, trimmedPage);
            doc.append("</div>");
        }

        doc.append("</body></html>");
        return doc.toString();
    }

    private static void appendPageBody(StringBuilder out, String rawPage) {
        Matcher bm = BBOX_TAG_PAT.matcher(rawPage);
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

        if (spans.isEmpty()) {
            appendBlocksHtml(out, rawPage, "");
            return;
        }

        // Preserve any page header line placed before the first BBOX (e.g. "## หน้า 2 / 2")
        String prefix = rawPage.substring(0, spans.get(0)[0]).trim();
        if (!prefix.isEmpty()) {
            String cleanHdr = prefix.replaceFirst("^#+\\s*", "").trim();
            out.append("<div class=\"page-tag\">").append(escapeHtml(cleanHdr)).append("</div>");
        }

        List<LayoutBlock> blocks = new ArrayList<>();
        for (int i = 0; i < spans.size(); i++) {
            int bodyStart = spans.get(i)[1];
            int bodyEnd = (i + 1 < spans.size()) ? spans.get(i + 1)[0] : rawPage.length();
            String body = rawPage.substring(bodyStart, bodyEnd).trim();
            if (body.isEmpty()) continue;
            float[] c = coords.get(i);
            blocks.add(new LayoutBlock(c[0], c[1], c[2], c[3], classes.get(i), body));
        }

        if (blocks.isEmpty()) {
            appendBlocksHtml(out, rawPage, "", 0.0f);
            return;
        }

        float pageMinX = 1.0f;
        float pageMaxX = 0.0f;
        for (LayoutBlock b : blocks) {
            pageMinX = Math.min(pageMinX, b.x1);
            pageMaxX = Math.max(pageMaxX, b.x2);
        }
        if (pageMaxX <= pageMinX) {
            pageMinX = 0.0f;
            pageMaxX = 1.0f;
        }
        final float pageSpan = Math.max(0.35f, pageMaxX - pageMinX);
        final float pageCenter = 0.5f * (pageMinX + pageMaxX);

        // Group same-vertical-band horizontally disjoint blocks into CSS Flex side-by-side rows
        int i = 0;
        while (i < blocks.size()) {
            LayoutBlock first = blocks.get(i);
            if ("TabRow".equalsIgnoreCase(first.cls)) {
                appendTabRowHtml(out, first.body, pageMinX, pageMaxX, pageSpan);
                i++;
                continue;
            }
            if ("Callout".equalsIgnoreCase(first.cls)) {
                out.append("<div class=\"callout\">")
                        .append(escapeHtmlWithFrac(first.body))
                        .append("</div>");
                i++;
                continue;
            }

            List<LayoutBlock> band = new ArrayList<>();
            band.add(first);
            int j = i + 1;
            while (j < blocks.size()) {
                LayoutBlock nxt = blocks.get(j);
                if ("TabRow".equalsIgnoreCase(nxt.cls) || "Callout".equalsIgnoreCase(nxt.cls)) break;
                float minY1 = first.y1, maxY2 = first.y2;
                for (LayoutBlock b : band) {
                    minY1 = Math.min(minY1, b.y1);
                    maxY2 = Math.max(maxY2, b.y2);
                }
                float ovY = Math.min(maxY2, nxt.y2) - Math.max(minY1, nxt.y1);
                float minH = Math.min(maxY2 - minY1, nxt.h());
                boolean sameBandY = ovY >= 0.35f * Math.max(0.01f, minH);
                boolean disjointX = true;
                for (LayoutBlock b : band) {
                    float ovX = Math.min(b.x2, nxt.x2) - Math.max(b.x1, nxt.x1);
                    if (ovX > 0.04f) {
                        disjointX = false;
                        break;
                    }
                }
                if (sameBandY && disjointX && band.size() < 4) {
                    band.add(nxt);
                    j++;
                } else {
                    break;
                }
            }

            if (band.size() >= 2) {
                band.sort((a, b) -> Float.compare(a.x1, b.x1));
                float leadPct = Math.min(55.0f, computeIndentPct(band.get(0), pageMinX, pageSpan));
                if (leadPct >= 3.5f) {
                    out.append(String.format(Locale.US, "<div class=\"band\" style=\"margin-left:%.1f%%;width:calc(100%% - %.1f%%);\">", leadPct, leadPct));
                } else {
                    out.append("<div class=\"band\">");
                }
                for (LayoutBlock colB : band) {
                    String flexStyle = String.format(Locale.US, "flex:%.3f 1 0;", Math.max(0.15f, colB.w()));
                    out.append("<div class=\"col\" style=\"").append(flexStyle).append("\">");
                    appendBlocksHtml(out, colB.body, alignClassForBlock(colB, pageMinX, pageMaxX, pageSpan, pageCenter), 0.0f);
                    out.append("</div>");
                }
                out.append("</div>");
            } else {
                String alignCls = alignClassForBlock(first, pageMinX, pageMaxX, pageSpan, pageCenter);
                float indentPct = alignCls.isEmpty() ? computeIndentPct(first, pageMinX, pageSpan) : 0.0f;
                appendBlocksHtml(out, first.body, alignCls, indentPct);
            }
            i = j;
        }
    }

    private static String alignClassForBlock(LayoutBlock b, float pageMinX, float pageMaxX, float pageSpan, float pageCenter) {
        if ("Table".equalsIgnoreCase(b.cls)) return "";
        float cx = 0.5f * (b.x1 + b.x2);
        boolean isHeading = "Title".equalsIgnoreCase(b.cls) || "Section-header".equalsIgnoreCase(b.cls);
        if (isHeading && Math.abs(cx - pageCenter) < 0.08f * pageSpan && b.w() < 0.78f * pageSpan) return "tc";
        float relLeft = (b.x1 - pageMinX) / pageSpan;
        if (relLeft >= 0.55f && (pageMaxX - b.x2) <= 0.06f * pageSpan && b.w() < 0.42f * pageSpan) return "tr";
        return "";
    }

    private static float computeIndentPct(LayoutBlock b, float pageMinX, float pageSpan) {
        if ("Table".equalsIgnoreCase(b.cls)) return 0.0f;
        float ratio = (b.x1 - pageMinX) / pageSpan;
        if (ratio < 0.035f) return 0.0f;
        if (ratio > 0.68f) ratio = 0.68f;
        return ratio * 100.0f;
    }

    private static void appendBlocksHtml(StringBuilder out, String body, String alignCls) {
        appendBlocksHtml(out, body, alignCls, 0.0f);
    }

    private static void appendBlocksHtml(StringBuilder out, String body, String alignCls, float indentPct) {
        Matcher m = HTML_TABLE_PAT.matcher(body);
        int last = 0;
        while (m.find()) {
            String before = body.substring(last, m.start()).trim();
            if (!before.isEmpty()) appendProseHtml(out, before, alignCls, indentPct);
            out.append(m.group(0));
            last = m.end();
        }
        String tail = body.substring(last).trim();
        if (!tail.isEmpty()) appendProseHtml(out, tail, alignCls, indentPct);
    }

    private static void appendProseHtml(StringBuilder out, String text, String alignCls, float indentPct) {
        String clsAttr = (alignCls != null && !alignCls.isEmpty()) ? (" class=\"" + alignCls + "\"") : "";
        String indentStyleAttr = (indentPct >= 3.5f)
                ? String.format(Locale.US, " style=\"margin-left:%.1f%%;\"", indentPct)
                : "";
        String[] lines = text.split("\\r?\\n", -1);
        int i = 0;
        while (i < lines.length) {
            String t = lines[i].trim();
            if (t.isEmpty()) {
                i++;
                continue;
            }
            if (isPipeLine(t)) {
                int j = i;
                List<String> pipeLines = new ArrayList<>();
                while (j < lines.length && isPipeLine(lines[j].trim())) {
                    pipeLines.add(lines[j].trim());
                    j++;
                }
                appendPipeTableHtml(out, pipeLines);
                i = j;
                continue;
            }
            int h = 0;
            while (h < t.length() && h < 6 && t.charAt(h) == '#') h++;
            if (h >= 1 && h <= 6 && h < t.length() && t.charAt(h) == ' ') {
                String tag = (h <= 3) ? ("h" + h) : "h3";
                out.append("<").append(tag).append(clsAttr).append(indentStyleAttr).append(">")
                        .append(escapeHtmlWithFrac(t.substring(h).trim()))
                        .append("</").append(tag).append(">");
                i++;
                continue;
            }
            if (t.startsWith("- ") || t.startsWith("* ") || t.startsWith("\u2022 ")) {
                String ulStyleAttr = (indentPct >= 3.5f)
                        ? String.format(Locale.US, " style=\"margin-left:calc(20px + %.1f%%);\"", indentPct)
                        : "";
                out.append("<ul").append(ulStyleAttr).append(">");
                while (i < lines.length) {
                    String li = lines[i].trim();
                    if (li.startsWith("- ") || li.startsWith("* ") || li.startsWith("\u2022 ")) {
                        out.append("<li>").append(escapeHtmlWithFrac(li.substring(2).trim())).append("</li>");
                        i++;
                    } else {
                        break;
                    }
                }
                out.append("</ul>");
                continue;
            }
            StringBuilder para = new StringBuilder();
            while (i < lines.length) {
                String cur = lines[i].trim();
                if (cur.isEmpty() || isPipeLine(cur) || isHeadingOrList(cur)) break;
                if (para.length() > 0) para.append('\n');
                para.append(cur);
                i++;
            }
            if (para.length() > 0) {
                out.append("<p").append(clsAttr).append(indentStyleAttr).append(">")
                        .append(escapeHtmlWithFrac(para.toString()))
                        .append("</p>");
            }
        }
    }

    private static void appendTabRowHtml(
            StringBuilder out, String rawBody, float pageMinX, float pageMaxX, float pageSpan) {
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
            appendBlocksHtml(out, rawBody, "", 0.0f);
            return;
        }
        List<Float> segX = new ArrayList<>();
        List<String> segTxt = new ArrayList<>();
        for (int k = 0; k < spans.size(); k++) {
            int s = spans.get(k)[1];
            int e = (k + 1 < spans.size()) ? spans.get(k + 1)[0] : rawBody.length();
            String txt = rawBody.substring(s, e).replace("\t", " ").trim();
            if (txt.isEmpty() && k + 1 < spans.size()) continue;
            segX.add(xs.get(k));
            segTxt.add(txt);
        }
        if (segTxt.isEmpty()) return;

        float leadPct = Math.max(0.0f, Math.min(78.0f, ((segX.get(0) - pageMinX) / pageSpan) * 100.0f));
        if (leadPct < 3.5f) leadPct = 0.0f;
        out.append(String.format(Locale.US, "<div class=\"tabrow\" style=\"padding-left:%.1f%%;\">", leadPct));
        for (int k = 0; k < segTxt.size(); k++) {
            if (k + 1 < segTxt.size()) {
                float slotPct = Math.max(8.0f, Math.min(92.0f, ((segX.get(k + 1) - segX.get(k)) / pageSpan) * 100.0f));
                out.append(String.format(Locale.US, "<div class=\"tabseg\" style=\"flex:0 0 %.1f%%;padding-right:10px;box-sizing:border-box;\">", slotPct));
            } else {
                out.append("<div class=\"tabseg\" style=\"flex:1 1 auto;min-width:10%;\">");
            }
            out.append(escapeHtmlWithFrac(segTxt.get(k))).append("</div>");
        }
        out.append("</div>");
    }

    private static String escapeHtmlWithFrac(String s) {
        if (s == null || s.isEmpty()) return "";
        Matcher fm = FRAC_PAT.matcher(s);
        if (!fm.find()) return escapeHtml(s);
        fm.reset();
        StringBuilder sb = new StringBuilder(s.length() + 32);
        int last = 0;
        while (fm.find()) {
            if (fm.start() > last) sb.append(escapeHtml(s.substring(last, fm.start())));
            sb.append("<span class=\"frac\"><span class=\"num\">")
                    .append(escapeHtml(fm.group(1).trim()))
                    .append("</span><span class=\"den\">")
                    .append(escapeHtml(fm.group(2).trim()))
                    .append("</span></span>");
            last = fm.end();
        }
        if (last < s.length()) sb.append(escapeHtml(s.substring(last)));
        return sb.toString();
    }

    private static boolean isHeadingOrList(String t) {
        if (t.startsWith("- ") || t.startsWith("* ") || t.startsWith("\u2022 ")) return true;
        int h = 0;
        while (h < t.length() && h < 6 && t.charAt(h) == '#') h++;
        return h >= 1 && h <= 6 && h < t.length() && t.charAt(h) == ' ';
    }

    private static boolean isPipeLine(String trimmed) {
        return trimmed.startsWith("|") && trimmed.endsWith("|") && trimmed.length() >= 3;
    }

    private static void appendPipeTableHtml(StringBuilder out, List<String> lines) {
        List<String[]> rows = new ArrayList<>();
        for (String line : lines) {
            if (PIPE_SEP_PAT.matcher(line).matches()) continue;
            String inner = line.substring(1, line.length() - 1);
            rows.add(inner.split("(?<!\\\\)\\|", -1));
        }
        if (rows.isEmpty()) return;
        out.append("<table>");
        for (int r = 0; r < rows.size(); r++) {
            String tag = (r == 0) ? "th" : "td";
            out.append("<tr>");
            for (String cell : rows.get(r)) {
                out.append("<").append(tag).append(">")
                        .append(escapeHtml(cell.trim()))
                        .append("</").append(tag).append(">");
            }
            out.append("</tr>");
        }
        out.append("</table>");
    }

    private static String escapeHtml(String s) {
        if (s == null || s.isEmpty()) return "";
        StringBuilder sb = new StringBuilder(s.length() + 16);
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '&': sb.append("&amp;"); break;
                case '<': sb.append("&lt;"); break;
                case '>': sb.append("&gt;"); break;
                case '"': sb.append("&quot;"); break;
                default: sb.append(c); break;
            }
        }
        return sb.toString();
    }
}
