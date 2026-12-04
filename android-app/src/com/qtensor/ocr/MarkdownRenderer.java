package com.qtensor.ocr;

import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.text.SpannableStringBuilder;
import android.text.Spanned;
import android.text.style.BackgroundColorSpan;
import android.text.style.ForegroundColorSpan;
import android.text.style.LeadingMarginSpan;
import android.text.style.RelativeSizeSpan;
import android.text.style.StyleSpan;
import android.text.style.TypefaceSpan;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.widget.HorizontalScrollView;
import android.widget.LinearLayout;
import android.widget.TableLayout;
import android.widget.TableRow;
import android.widget.TextView;
import android.widget.Toast;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public final class MarkdownRenderer {
    private static final int ACCENT_AMBER   = 0xFFD97706;
    private static final int ACCENT_BLUE    = 0xFF2563EB;

    private static final Pattern HTML_TABLE_PATTERN =
            Pattern.compile("(?is)<table\\b[^>]*>(.*?)</table>");
    private static final Pattern HTML_TR_PATTERN =
            Pattern.compile("(?is)<tr\\b[^>]*>(.*?)</tr>");
    private static final Pattern HTML_CELL_PATTERN =
            Pattern.compile("(?is)<(th|td)\\b([^>]*)>(.*?)</\\1>");
    private static final Pattern COLSPAN_PATTERN =
            Pattern.compile("(?is)\\bcolspan\\s*=\\s*[\"']?(\\d+)");
    private static final Pattern HTML_HEADING_PATTERN =
            Pattern.compile("(?is)<h([1-6])\\b[^>]*>(.*?)</h\\1>");
    private static final Pattern HTML_BOLD_PATTERN =
            Pattern.compile("(?is)<(b|strong)\\b[^>]*>(.*?)</\\1>");
    private static final Pattern HTML_ITALIC_PATTERN =
            Pattern.compile("(?is)<(i|em)\\b[^>]*>(.*?)</\\1>");
    private static final Pattern HTML_BLOCK_BREAK_PATTERN =
            Pattern.compile("(?is)</?(?:p|div|center|section|article|header|footer|figure|figcaption)[^>]*>");
    private static final Pattern HTML_HR_PATTERN =
            Pattern.compile("(?is)<hr\\b[^>]*/?>");
    private static final Pattern HTML_TAG_PATTERN =
            Pattern.compile("(?is)</?(?:p|div|span|b|strong|i|em|u|ul|ol|li|h[1-6]|sup|sub|thead|tbody|tfoot|caption|colgroup|col|td|th|tr|table|center|small|font|a|img)[^>]*>");
    private static final Pattern ORDERED_LIST_PREFIX =
            Pattern.compile("^((?:\\([0-9ก-๙a-zA-Z]+\\)|(?:[0-9]+|[๐-๙]+)(?:\\.(?:[0-9]+|[๐-๙]+))*\\.?|[ก-ฮ]\\.))\\s+(.*)$");
    private static final Pattern LATEX_FRAC_PAT =
            Pattern.compile("\\\\frac\\s*\\{([^{}]+)\\}\\s*\\{([^{}]+)\\}");
    private static final Pattern LATEX_SQRT_PAT =
            Pattern.compile("\\\\sqrt\\s*\\{([^{}]+)\\}");
    private static final Pattern LATEX_TEXT_PAT =
            Pattern.compile("\\\\(?:text|mathrm|mathbf|mathit|operatorname)\\s*\\{([^{}]+)\\}");
    private static final Pattern LATEX_TABULAR_PAT =
            Pattern.compile("(?is)\\\\begin\\{tabular\\}(?:\\[[^\\]]*\\])?\\{[^}]*\\}(.*?)\\\\end\\{tabular\\}");
    private static final Pattern BBOX_TAG_PAT =
            Pattern.compile("(?is)<!--\\s*BBOX:([0-9.]+),([0-9.]+),([0-9.]+),([0-9.]+),([^>]*?)\\s*-->");
    private static final Pattern LATEX_MULTICOL_PAT =
            Pattern.compile("(?is)\\\\multicolumn\\{(\\d+)\\}\\{[^}]*\\}\\{(.*)\\}");

    private static final class LayoutBlock {
        final float x1, y1, x2, y2;
        final String cls;
        final String body;
        LayoutBlock(float x1, float y1, float x2, float y2, String cls, String body) {
            this.x1 = x1; this.y1 = y1; this.x2 = x2; this.y2 = y2;
            this.cls = cls; this.body = body;
        }
        float w() { return Math.max(0.01f, x2 - x1); }
        float h() { return Math.max(0.01f, y2 - y1); }
    }

    private static final class TableCell {
        final String text;
        final int colspan;
        final boolean isHeaderCell;

        TableCell(String text, int colspan, boolean isHeaderCell) {
            this.text = text;
            this.colspan = Math.max(1, colspan);
            this.isHeaderCell = isHeaderCell;
        }
    }

    private static int textPrimary(boolean light)   { return light ? Color.parseColor("#0F172A") : Color.parseColor("#F8FAFC"); }
    private static int textSecondary(boolean light) { return light ? Color.parseColor("#475569") : Color.parseColor("#94A3B8"); }
    private static int codeBg(boolean light)        { return light ? Color.parseColor("#F1F5F9") : Color.parseColor("#0B0E14"); }
    private static int codeBorder(boolean light)    { return light ? Color.parseColor("#CBD5E1") : Color.parseColor("#2A3244"); }
    private static int codeText(boolean light)      { return light ? Color.parseColor("#1E293B") : Color.parseColor("#E2E8F0"); }
    private static int inlineCodeBg(boolean light)  { return light ? Color.parseColor("#E2E8F0") : Color.parseColor("#263042"); }
    private static int thinkBg(boolean light)       { return light ? Color.parseColor("#F8FAFC") : Color.parseColor("#111622"); }
    private static int thinkBorder(boolean light)   { return light ? Color.parseColor("#CBD5E1") : Color.parseColor("#334155"); }
    private static int quoteBg(boolean light)       { return light ? Color.parseColor("#F8FAFC") : Color.parseColor("#111827"); }
    private static int tableHeaderBg(boolean light) { return light ? Color.parseColor("#E2E8F0") : Color.parseColor("#1E293B"); }
    private static int tableCellBg(boolean light)   { return light ? Color.parseColor("#FFFFFF") : Color.parseColor("#0F172A"); }
    private static int tableAltBg(boolean light)    { return light ? Color.parseColor("#F8FAFC") : Color.parseColor("#131C2E"); }

    private static int dp(Context ctx, int v) {
        return Math.round(TypedValue.applyDimension(
                TypedValue.COMPLEX_UNIT_DIP, v, ctx.getResources().getDisplayMetrics()));
    }

    private static GradientDrawable rounded(Context ctx, int fill, int radiusDp, int stroke) {
        GradientDrawable gd = new GradientDrawable();
        gd.setColor(fill);
        gd.setCornerRadius(dp(ctx, radiusDp));
        gd.setStroke(dp(ctx, 1), stroke);
        return gd;
    }

    public static void renderAiMessage(Context ctx, LinearLayout container, String rawText, boolean isStreaming) {
        renderAiMessage(ctx, container, rawText, isStreaming, false);
    }

    public static void renderAiMessage(Context ctx, LinearLayout container, String rawText, boolean isStreaming, boolean lightTheme) {
        container.removeAllViews();
        if (rawText == null || rawText.isEmpty()) {
            TextView tv = makeBodyView(ctx, isStreaming ? "▍" : "...", isStreaming, lightTheme);
            container.addView(tv);
            return;
        }

        String text = rawText;
        String thinkBody = null;
        boolean thinkStillOpen = false;

        int tOpen = text.indexOf("<think>");
        if (tOpen >= 0) {
            int tClose = text.indexOf("</think>", tOpen + 7);
            if (tClose >= 0) {
                thinkBody = text.substring(tOpen + 7, tClose).trim();
                text = (text.substring(0, tOpen) + text.substring(tClose + 8)).trim();
            } else {
                thinkStillOpen = true;
                thinkBody = text.substring(tOpen + 7).trim();
                text = text.substring(0, tOpen).trim();
            }
        }

        if (thinkBody != null && !thinkBody.isEmpty()) {
            addThinkCard(ctx, container, thinkBody, thinkStillOpen, isStreaming, lightTheme);
        }

        text = normalizeMarkdownText(text);
        if (text.isEmpty()) {
            if (thinkStillOpen) return;
            if (thinkBody == null) container.addView(makeBodyView(ctx, rawText, isStreaming, lightTheme));
            return;
        }

        // Check if 2D BBOX layout metadata is attached (for centered headers & side-by-side blocks)
        List<LayoutBlock> layoutBlocks = parseLayoutBlocks(rawText, isStreaming);
        if (!layoutBlocks.isEmpty()) {
            render2DBands(ctx, container, layoutBlocks, isStreaming, lightTheme);
            return;
        }

        renderSegments(ctx, container, text, isStreaming, lightTheme);
    }

    private static void renderSegments(
            Context ctx, LinearLayout container, String text, boolean isStreaming, boolean lightTheme) {
        // Split fenced code blocks (```lang\n...\n```), keeping prose formatted
        int pos = 0;
        while (pos < text.length()) {
            int fenceStart = text.indexOf("```", pos);
            if (fenceStart < 0) {
                String rem = text.substring(pos).trim();
                if (!rem.isEmpty()) addRichBlocks(ctx, container, rem, isStreaming, lightTheme);
                break;
            }
            if (fenceStart > pos) {
                String before = text.substring(pos, fenceStart).trim();
                if (!before.isEmpty()) addRichBlocks(ctx, container, before, isStreaming, lightTheme);
            }
            int nl = text.indexOf('\n', fenceStart + 3);
            String lang = "code";
            int codeStart = fenceStart + 3;
            if (nl > fenceStart + 3 && nl - fenceStart < 24) {
                String maybeLang = text.substring(fenceStart + 3, nl).trim();
                if (!maybeLang.isEmpty()) lang = maybeLang;
                codeStart = nl + 1;
            } else if (nl == fenceStart + 3) {
                codeStart = nl + 1;
            }
            int fenceEnd = text.indexOf("```", codeStart);
            if ("markdown".equalsIgnoreCase(lang) || "md".equalsIgnoreCase(lang)) {
                String mdInner = (fenceEnd < 0) ? text.substring(codeStart) : text.substring(codeStart, fenceEnd);
                if (!mdInner.trim().isEmpty()) addRichBlocks(ctx, container, mdInner.trim(), isStreaming, lightTheme);
                if (fenceEnd < 0) break;
                pos = fenceEnd + 3;
                continue;
            }
            if (fenceEnd < 0) {
                String code = text.substring(codeStart);
                addCodeCard(ctx, container, lang, code, isStreaming, lightTheme);
                break;
            } else {
                String code = text.substring(codeStart, fenceEnd);
                if (code.endsWith("\n")) code = code.substring(0, code.length() - 1);
                addCodeCard(ctx, container, lang, code, isStreaming, lightTheme);
                pos = fenceEnd + 3;
            }
        }
    }

    private static List<LayoutBlock> parseLayoutBlocks(String raw, boolean isStreaming) {
        List<LayoutBlock> list = new ArrayList<>();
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
            String body = normalizeMarkdownText(raw.substring(bodyStart, bodyEnd));
            if (isStreaming && body.contains("\\begin{tabular") && !body.contains("\\end{tabular")) {
                body = closeStreamingTabular(body);
                body = normalizeMarkdownText(body);
            }
            if (body.isEmpty()) continue;
            float[] c = coords.get(i);
            list.add(new LayoutBlock(c[0], c[1], c[2], c[3], classes.get(i), body));
        }
        return list;
    }

    private static String closeStreamingTabular(String s) {
        int idx = s.lastIndexOf("\\begin{tabular");
        if (idx < 0) return s;
        String tail = s.substring(idx);
        int lastSlash = Math.max(tail.lastIndexOf("\\\\"), tail.lastIndexOf("\\\n"));
        if (lastSlash > 0) {
            return s.substring(0, idx) + tail.substring(0, lastSlash) + "\n\\end{tabular}";
        }
        return s.substring(0, idx);
    }

    private static void render2DBands(
            Context ctx, LinearLayout container, List<LayoutBlock> blocks, boolean isStreaming, boolean lightTheme) {
        int i = 0;
        while (i < blocks.size()) {
            LayoutBlock first = blocks.get(i);
            if (first.body.contains("PAGE_BREAK")) {
                String cleaned = first.body.replaceAll("(?is)<!--\\s*PAGE_BREAK\\s*-->", "").trim();
                addDividerRule(ctx, container, lightTheme);
                if (!cleaned.isEmpty()) {
                    renderSingleAlignedBlock(ctx, container, new LayoutBlock(first.x1, first.y1, first.x2, first.y2, first.cls, cleaned), isStreaming, lightTheme);
                }
                i++;
                continue;
            }
            List<LayoutBlock> band = new ArrayList<>();
            band.add(first);
            int j = i + 1;
            while (j < blocks.size()) {
                LayoutBlock nxt = blocks.get(j);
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
                if (sameBandY && disjointX && band.size() < 3) {
                    band.add(nxt);
                    j++;
                } else {
                    break;
                }
            }

            if (band.size() >= 2) {
                band.sort((a, b) -> Float.compare(a.x1, b.x1));
                LinearLayout row = new LinearLayout(ctx);
                row.setOrientation(LinearLayout.HORIZONTAL);
                row.setGravity(Gravity.TOP);
                LinearLayout.LayoutParams rLp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                rLp.bottomMargin = dp(ctx, 6);
                row.setLayoutParams(rLp);
                for (int c = 0; c < band.size(); c++) {
                    LayoutBlock colB = band.get(c);
                    LinearLayout col = new LinearLayout(ctx);
                    col.setOrientation(LinearLayout.VERTICAL);
                    float wWeight = Math.max(0.18f, colB.w());
                    LinearLayout.LayoutParams cLp = new LinearLayout.LayoutParams(
                            0, LinearLayout.LayoutParams.WRAP_CONTENT, wWeight);
                    if (c + 1 < band.size()) cLp.rightMargin = dp(ctx, 8);
                    col.setLayoutParams(cLp);
                    renderSegments(ctx, col, colB.body, isStreaming, lightTheme);
                    applyGravityToBlock(col, computeAlignGravity(colB));
                    row.addView(col);
                }
                container.addView(row);
            } else {
                renderSingleAlignedBlock(ctx, container, first, isStreaming, lightTheme);
            }
            i = j;
        }
    }

    private static int computeAlignGravity(LayoutBlock b) {
        float cx = 0.5f * (b.x1 + b.x2);
        if (Math.abs(cx - 0.5f) < 0.08f && b.w() < 0.78f && !"Table".equalsIgnoreCase(b.cls)) {
            return Gravity.CENTER_HORIZONTAL;
        }
        if (b.x1 >= 0.50f && b.w() < 0.50f && !"Table".equalsIgnoreCase(b.cls)) {
            return Gravity.END;
        }
        return Gravity.START;
    }

    private static void applyGravityToBlock(LinearLayout col, int gravity) {
        if (gravity == Gravity.START) return;
        for (int k = 0; k < col.getChildCount(); k++) {
            View child = col.getChildAt(k);
            if (child instanceof TextView) {
                ((TextView) child).setGravity(gravity);
            }
        }
    }

    private static void renderSingleAlignedBlock(
            Context ctx, LinearLayout container, LayoutBlock b, boolean isStreaming, boolean lightTheme) {
        LinearLayout sub = new LinearLayout(ctx);
        sub.setOrientation(LinearLayout.VERTICAL);
        sub.setLayoutParams(new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));
        renderSegments(ctx, sub, b.body, isStreaming, lightTheme);
        applyGravityToBlock(sub, computeAlignGravity(b));
        container.addView(sub);
    }

    private static void addRichBlocks(
            Context ctx, LinearLayout container, String block, boolean isStreaming, boolean lightTheme) {
        String source = block;
        // Close any still-streaming HTML table after its last completed </tr> so tables render live
        if (isStreaming) {
            String low = source.toLowerCase(Locale.US);
            int lastOpenTbl = low.lastIndexOf("<table");
            int lastCloseTbl = low.lastIndexOf("</table>");
            if (lastOpenTbl >= 0 && lastOpenTbl > lastCloseTbl) {
                int lastTrEnd = low.lastIndexOf("</tr>");
                if (lastTrEnd > lastOpenTbl) {
                    source = source.substring(0, lastTrEnd + 5) + "</table>";
                } else {
                    source = source.substring(0, lastOpenTbl).trim();
                }
            }
        }

        Matcher m = HTML_TABLE_PATTERN.matcher(source);
        int last = 0;
        boolean foundHtmlTable = false;
        while (m.find()) {
            foundHtmlTable = true;
            if (m.start() > last) {
                String pre = source.substring(last, m.start()).trim();
                if (!pre.isEmpty()) addProseAndPipeTables(ctx, container, pre, isStreaming, lightTheme);
            }
            List<List<TableCell>> rows = parseHtmlTableRows(m.group(1));
            if (!rows.isEmpty()) {
                addTableView(ctx, container, rows, false, isStreaming, lightTheme);
            }
            last = m.end();
        }
        if (foundHtmlTable) {
            if (last < source.length()) {
                String tail = source.substring(last).trim();
                if (!tail.isEmpty()) addProseAndPipeTables(ctx, container, tail, isStreaming, lightTheme);
            }
        } else {
            addProseAndPipeTables(ctx, container, source, isStreaming, lightTheme);
        }
    }

    private static List<List<TableCell>> parseHtmlTableRows(String htmlInner) {
        List<List<TableCell>> rows = new ArrayList<>();
        if (htmlInner == null) return rows;
        Matcher trM = HTML_TR_PATTERN.matcher(htmlInner);
        while (trM.find()) {
            List<TableCell> cells = new ArrayList<>();
            Matcher cellM = HTML_CELL_PATTERN.matcher(trM.group(1));
            while (cellM.find()) {
                String tag = cellM.group(1);
                String attrs = cellM.group(2);
                String rawCell = cellM.group(3);
                int colspan = 1;
                if (attrs != null && !attrs.isEmpty()) {
                    Matcher cm = COLSPAN_PATTERN.matcher(attrs);
                    if (cm.find()) {
                        try {
                            colspan = Math.max(1, Math.min(16, Integer.parseInt(cm.group(1))));
                        } catch (NumberFormatException ignored) {}
                    }
                }
                String cleaned = unescapeHtmlEntities(
                        rawCell.replaceAll("(?i)<br\\s*/?>", "\n").replaceAll("<[^>]+>", "")).trim();
                cells.add(new TableCell(cleaned, colspan, "th".equalsIgnoreCase(tag)));
            }
            if (!cells.isEmpty()) rows.add(cells);
        }
        return rows;
    }

    private static boolean isMarkdownSeparatorRow(String line) {
        if (line == null) return false;
        String t = line.trim();
        if (!t.contains("|") || !t.contains("--")) return false;
        return t.matches("^\\|?\\s*:?-{2,}:?(\\s*\\|\\s*:?-{2,}:?)+\\s*\\|?$");
    }

    private static boolean isHorizontalRuleLine(String line) {
        if (line == null) return false;
        String t = line.trim();
        return t.equals("---") || t.equals("***") || t.equals("___")
                || t.matches("^[-*_]{3,}$");
    }

    private static List<TableCell> splitPipeCells(String line, boolean headerRow) {
        String t = line.trim();
        if (t.startsWith("|")) t = t.substring(1);
        if (t.endsWith("|")) t = t.substring(0, t.length() - 1);
        String[] parts = t.split("(?<!\\\\)\\|", -1);
        List<TableCell> out = new ArrayList<>(parts.length);
        for (String p : parts) {
            out.add(new TableCell(p.replace("\\|", "|").trim(), 1, headerRow));
        }
        return out;
    }

    private static void addProseAndPipeTables(
            Context ctx, LinearLayout container, String prose, boolean isStreaming, boolean lightTheme) {
        String normalizedProse = preprocessHtmlInProse(prose);
        String[] lines = normalizedProse.split("\n", -1);
        StringBuilder curProse = new StringBuilder();
        int i = 0;
        while (i < lines.length) {
            if (i + 1 < lines.length && lines[i].contains("|") && isMarkdownSeparatorRow(lines[i + 1])) {
                if (curProse.length() > 0) {
                    addDocumentProseBlocks(ctx, container, curProse.toString().trim(), isStreaming, lightTheme);
                    curProse.setLength(0);
                }
                List<List<TableCell>> rows = new ArrayList<>();
                rows.add(splitPipeCells(lines[i], true));
                i += 2;
                while (i < lines.length && lines[i].contains("|") && !lines[i].trim().isEmpty()) {
                    if (!isMarkdownSeparatorRow(lines[i])) {
                        rows.add(splitPipeCells(lines[i], false));
                    }
                    i++;
                }
                addTableView(ctx, container, rows, true, isStreaming, lightTheme);
                continue;
            }
            if (isHorizontalRuleLine(lines[i])) {
                if (curProse.length() > 0) {
                    addDocumentProseBlocks(ctx, container, curProse.toString().trim(), isStreaming, lightTheme);
                    curProse.setLength(0);
                }
                addDividerRule(ctx, container, lightTheme);
                i++;
                continue;
            }
            if (curProse.length() > 0) curProse.append('\n');
            curProse.append(lines[i]);
            i++;
        }
        if (curProse.length() > 0) {
            String tail = curProse.toString().trim();
            if (!tail.isEmpty()) addDocumentProseBlocks(ctx, container, tail, isStreaming, lightTheme);
        }
    }

    private static String preprocessHtmlInProse(String prose) {
        if (prose == null || prose.isEmpty()) return "";
        String s = prose;
        if (s.indexOf('<') >= 0) {
            s = HTML_HR_PATTERN.matcher(s).replaceAll("\n---\n");
            Matcher hm = HTML_HEADING_PATTERN.matcher(s);
            StringBuffer hsb = new StringBuffer();
            while (hm.find()) {
                int lvl = Math.max(1, Math.min(6, Integer.parseInt(hm.group(1))));
                StringBuilder prefix = new StringBuilder("\n");
                for (int k = 0; k < lvl; k++) prefix.append('#');
                prefix.append(' ').append(hm.group(2).trim()).append('\n');
                hm.appendReplacement(hsb, Matcher.quoteReplacement(prefix.toString()));
            }
            hm.appendTail(hsb);
            s = hsb.toString();
            s = HTML_BOLD_PATTERN.matcher(s).replaceAll("**$2**");
            s = HTML_ITALIC_PATTERN.matcher(s).replaceAll("*$2*");
            s = HTML_BLOCK_BREAK_PATTERN.matcher(s).replaceAll("\n");
            s = HTML_TAG_PATTERN.matcher(s).replaceAll("");
        }
        return unescapeHtmlEntities(s);
    }

    private static void addDividerRule(Context ctx, LinearLayout container, boolean lightTheme) {
        View rule = new View(ctx);
        rule.setBackgroundColor(codeBorder(lightTheme));
        LinearLayout.LayoutParams rLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, Math.max(1, dp(ctx, 1)));
        rLp.topMargin = dp(ctx, 8);
        rLp.bottomMargin = dp(ctx, 8);
        rule.setLayoutParams(rLp);
        container.addView(rule);
    }

    private static void addDocumentProseBlocks(
            Context ctx, LinearLayout container, String prose, boolean isStreaming, boolean lightTheme) {
        String[] lines = prose.split("\n", -1);
        int i = 0;
        while (i < lines.length) {
            String rawLine = lines[i];
            String trimmed = rawLine.trim();
            if (trimmed.isEmpty()) {
                i++;
                continue;
            }

            // 1) Heading (#..######, also handles bold-wrapped "**# Heading**")
            String headCheck = trimmed;
            if (headCheck.startsWith("**#") && headCheck.endsWith("**") && headCheck.length() > 5) {
                headCheck = headCheck.substring(2, headCheck.length() - 2).trim();
            }
            int hashCount = parseHeadingLevel(headCheck);
            if (hashCount > 0) {
                String headText = headCheck.substring(hashCount).trim();
                addHeadingBlock(ctx, container, hashCount, headText, isStreaming, lightTheme);
                i++;
                continue;
            }

            // 2) Blockquote block (> ...)
            if (trimmed.startsWith(">")) {
                StringBuilder qSb = new StringBuilder();
                while (i < lines.length && lines[i].trim().startsWith(">")) {
                    String qLine = lines[i].trim().substring(1);
                    if (qLine.startsWith(" ")) qLine = qLine.substring(1);
                    if (qSb.length() > 0) qSb.append('\n');
                    qSb.append(qLine);
                    i++;
                }
                addQuoteCard(ctx, container, qSb.toString(), isStreaming, lightTheme);
                continue;
            }

            // 3) Paragraph / list block (coalesced until blank line, heading, or quote)
            StringBuilder paraSb = new StringBuilder();
            while (i < lines.length) {
                String ln = lines[i];
                String t = ln.trim();
                if (t.isEmpty()) break;
                String hc = (t.startsWith("**#") && t.endsWith("**") && t.length() > 5)
                        ? t.substring(2, t.length() - 2).trim() : t;
                if (parseHeadingLevel(hc) > 0 || t.startsWith(">")) break;
                if (paraSb.length() > 0) paraSb.append('\n');
                paraSb.append(ln);
                i++;
            }
            if (paraSb.length() > 0) {
                TextView tv = makeBodyView(ctx, "", isStreaming, lightTheme);
                tv.setText(buildStyledParagraph(ctx, paraSb.toString(), lightTheme, isStreaming && i >= lines.length));
                LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                lp.bottomMargin = dp(ctx, 6);
                tv.setLayoutParams(lp);
                container.addView(tv);
            }
        }
    }

    private static int parseHeadingLevel(String trimmed) {
        if (trimmed == null || !trimmed.startsWith("#")) return 0;
        int h = 0;
        while (h < trimmed.length() && h < 6 && trimmed.charAt(h) == '#') h++;
        if (h >= 1 && h <= 6 && h < trimmed.length() && trimmed.charAt(h) == ' ') {
            return h;
        }
        return 0;
    }

    private static void addHeadingBlock(
            Context ctx, LinearLayout container, int level, String text, boolean isStreaming, boolean lightTheme) {
        TextView tv = new TextView(ctx);
        float sp;
        switch (level) {
            case 1: sp = 19.5f; break;
            case 2: sp = 17.2f; break;
            case 3: sp = 15.8f; break;
            default: sp = 14.8f; break;
        }
        SpannableStringBuilder ssb = new SpannableStringBuilder();
        appendInlineFormatted(ssb, text, lightTheme, false);
        tv.setText(ssb);
        tv.setTextColor(textPrimary(lightTheme));
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, sp);
        tv.setTypeface(Typeface.create("sans-serif-medium", Typeface.BOLD));
        tv.setLineSpacing(dp(ctx, 2), 1.15f);
        tv.setTextIsSelectable(!isStreaming);

        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.topMargin = (container.getChildCount() == 0) ? dp(ctx, 2) : dp(ctx, 10);
        lp.bottomMargin = (level <= 2) ? dp(ctx, 4) : dp(ctx, 5);
        tv.setLayoutParams(lp);
        container.addView(tv);

        if (level <= 2) {
            View underline = new View(ctx);
            underline.setBackgroundColor(codeBorder(lightTheme));
            LinearLayout.LayoutParams uLp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, Math.max(1, dp(ctx, 1)));
            uLp.bottomMargin = dp(ctx, 6);
            underline.setLayoutParams(uLp);
            container.addView(underline);
        }
    }

    private static void addQuoteCard(
            Context ctx, LinearLayout container, String quoteText, boolean isStreaming, boolean lightTheme) {
        LinearLayout box = new LinearLayout(ctx);
        box.setOrientation(LinearLayout.HORIZONTAL);
        box.setBackground(rounded(ctx, quoteBg(lightTheme), 8, codeBorder(lightTheme)));
        LinearLayout.LayoutParams bLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        bLp.topMargin = dp(ctx, 4);
        bLp.bottomMargin = dp(ctx, 6);
        box.setLayoutParams(bLp);

        View bar = new View(ctx);
        bar.setBackgroundColor(ACCENT_BLUE);
        bar.setLayoutParams(new LinearLayout.LayoutParams(dp(ctx, 3), LinearLayout.LayoutParams.MATCH_PARENT));
        box.addView(bar);

        TextView tv = makeBodyView(ctx, "", isStreaming, lightTheme);
        tv.setText(buildStyledParagraph(ctx, quoteText, lightTheme, isStreaming));
        tv.setTextColor(textSecondary(lightTheme));
        tv.setPadding(dp(ctx, 10), dp(ctx, 7), dp(ctx, 10), dp(ctx, 7));
        tv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        box.addView(tv);
        container.addView(box);
    }

    private static void addTableView(
            Context ctx, LinearLayout container, List<List<TableCell>> rows,
            boolean firstRowHeader, boolean isStreaming, boolean lightTheme) {
        if (rows == null || rows.isEmpty()) return;
        int maxCols = 1;
        for (List<TableCell> r : rows) {
            int spanSum = 0;
            for (TableCell c : r) spanSum += c.colspan;
            if (spanSum > maxCols) maxCols = spanSum;
        }

        HorizontalScrollView hsv = new HorizontalScrollView(ctx);
        hsv.setHorizontalScrollBarEnabled(false);
        LinearLayout.LayoutParams hsvLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        hsvLp.topMargin = dp(ctx, 6);
        hsvLp.bottomMargin = dp(ctx, 8);
        hsv.setLayoutParams(hsvLp);
        hsv.setBackground(rounded(ctx, tableCellBg(lightTheme), 10, codeBorder(lightTheme)));
        hsv.setPadding(dp(ctx, 1), dp(ctx, 1), dp(ctx, 1), dp(ctx, 1));

        TableLayout table = new TableLayout(ctx);
        for (int rIdx = 0; rIdx < rows.size(); rIdx++) {
            List<TableCell> r = rows.get(rIdx);
            TableRow tr = new TableRow(ctx);
            boolean rowHasTh = true;
            for (TableCell c : r) {
                if (!c.isHeaderCell) {
                    rowHasTh = false;
                    break;
                }
            }
            boolean isHeader = (firstRowHeader && rIdx == 0) || rowHasTh;
            int bg = isHeader ? tableHeaderBg(lightTheme)
                    : ((rIdx % 2 == 0) ? tableCellBg(lightTheme) : tableAltBg(lightTheme));
            tr.setBackgroundColor(bg);

            int colUsed = 0;
            for (int cIdx = 0; cIdx < r.size(); cIdx++) {
                TableCell cell = r.get(cIdx);
                TextView tv = new TextView(ctx);
                tv.setText(buildStyledProse(cell.text, lightTheme, false));
                tv.setTextColor(textPrimary(lightTheme));
                tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, maxCols >= 6 ? 11.5f : 12.5f);
                if (isHeader) tv.setTypeface(Typeface.DEFAULT_BOLD);
                int padX = maxCols >= 6 ? 7 : 9;
                tv.setPadding(dp(ctx, padX), dp(ctx, 6), dp(ctx, padX), dp(ctx, 6));
                tv.setMaxWidth(dp(ctx, cell.colspan > 1 ? 260 * cell.colspan : (maxCols <= 2 ? 190 : 210)));
                tv.setTextIsSelectable(!isStreaming);
                TableRow.LayoutParams cellLp = new TableRow.LayoutParams(
                        TableRow.LayoutParams.WRAP_CONTENT, TableRow.LayoutParams.WRAP_CONTENT);
                cellLp.span = cell.colspan;
                tv.setLayoutParams(cellLp);
                tr.addView(tv);
                colUsed += cell.colspan;
            }
            while (colUsed < maxCols) {
                TextView padTv = new TextView(ctx);
                padTv.setText("");
                padTv.setPadding(dp(ctx, 8), dp(ctx, 7), dp(ctx, 8), dp(ctx, 7));
                tr.addView(padTv);
                colUsed++;
            }
            table.addView(tr);
            if (rIdx + 1 < rows.size()) {
                View sep = new View(ctx);
                sep.setBackgroundColor(codeBorder(lightTheme));
                sep.setLayoutParams(new TableLayout.LayoutParams(
                        TableLayout.LayoutParams.MATCH_PARENT, Math.max(1, dp(ctx, 1))));
                table.addView(sep);
            }
        }
        hsv.addView(table);
        container.addView(hsv);
    }

    private static void addThinkCard(
            Context ctx, LinearLayout container, String thinkBody, boolean startExpanded, boolean isStreaming, boolean lightTheme) {
        LinearLayout card = new LinearLayout(ctx);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setBackground(rounded(ctx, thinkBg(lightTheme), 10, thinkBorder(lightTheme)));
        card.setPadding(dp(ctx, 10), dp(ctx, 8), dp(ctx, 10), dp(ctx, 8));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.bottomMargin = dp(ctx, 8);
        card.setLayoutParams(lp);

        TextView hdr = new TextView(ctx);
        hdr.setTextColor(ACCENT_AMBER);
        hdr.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        hdr.setTypeface(Typeface.DEFAULT_BOLD);

        TextView body = new TextView(ctx);
        body.setText(thinkBody);
        body.setTextColor(textSecondary(lightTheme));
        body.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        body.setPadding(0, dp(ctx, 6), 0, 0);
        body.setTextIsSelectable(!isStreaming);

        final boolean[] expanded = new boolean[]{startExpanded};
        body.setVisibility(expanded[0] ? View.VISIBLE : View.GONE);
        hdr.setText((expanded[0] ? "▼ " : "▶ ") + "💭 ความคิดของ AI (" + thinkBody.length() + " chars)");

        hdr.setOnClickListener(v -> {
            expanded[0] = !expanded[0];
            body.setVisibility(expanded[0] ? View.VISIBLE : View.GONE);
            hdr.setText((expanded[0] ? "▼ " : "▶ ") + "💭 ความคิดของ AI (" + thinkBody.length() + " chars)");
        });

        card.addView(hdr);
        card.addView(body);
        container.addView(card);
    }

    private static void addCodeCard(
            Context ctx, LinearLayout container, String lang, String code, boolean isStreaming, boolean lightTheme) {
        LinearLayout card = new LinearLayout(ctx);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setBackground(rounded(ctx, codeBg(lightTheme), 10, codeBorder(lightTheme)));
        card.setPadding(dp(ctx, 10), dp(ctx, 7), dp(ctx, 10), dp(ctx, 9));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.topMargin = dp(ctx, 4);
        lp.bottomMargin = dp(ctx, 6);
        card.setLayoutParams(lp);

        LinearLayout top = new LinearLayout(ctx);
        top.setOrientation(LinearLayout.HORIZONTAL);
        top.setGravity(Gravity.CENTER_VERTICAL);

        TextView langTv = new TextView(ctx);
        langTv.setText(lang);
        langTv.setTextColor(ACCENT_BLUE);
        langTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        langTv.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        langTv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        TextView copyBtn = new TextView(ctx);
        copyBtn.setText("Copy");
        copyBtn.setTextColor(textPrimary(lightTheme));
        copyBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        copyBtn.setBackground(rounded(ctx, inlineCodeBg(lightTheme), 8, codeBorder(lightTheme)));
        copyBtn.setPadding(dp(ctx, 8), dp(ctx, 3), dp(ctx, 8), dp(ctx, 3));
        copyBtn.setOnClickListener(v -> {
            ClipboardManager cm = (ClipboardManager) ctx.getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null) {
                cm.setPrimaryClip(ClipData.newPlainText("code", code));
                Toast.makeText(ctx, "คัดลอกโค้ดแล้ว", Toast.LENGTH_SHORT).show();
            }
        });

        top.addView(langTv);
        top.addView(copyBtn);
        card.addView(top);

        TextView codeTv = new TextView(ctx);
        codeTv.setText(code);
        codeTv.setTextColor(codeText(lightTheme));
        codeTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        codeTv.setTypeface(Typeface.MONOSPACE);
        codeTv.setPadding(0, dp(ctx, 6), 0, 0);
        codeTv.setTextIsSelectable(!isStreaming);
        card.addView(codeTv);

        container.addView(card);
    }

    // Smooth in-place streaming update (reuses a single TextView — zero view churn / zero flicker at 60 FPS).
    public static void renderStreamingInPlace(Context ctx, LinearLayout container, String rawText, boolean lightTheme) {
        renderStreamingInPlace(ctx, container, rawText, lightTheme, 0.72f);
    }

    public static void renderStreamingInPlace(
            Context ctx, LinearLayout container, String rawText, boolean lightTheme, float pulseAlpha) {
        TextView tv;
        if (container.getChildCount() == 1 && container.getChildAt(0) instanceof TextView) {
            tv = (TextView) container.getChildAt(0);
        } else {
            container.removeAllViews();
            tv = makeBodyView(ctx, "", true, lightTheme);
            container.addView(tv);
        }

        float clampedPulse = Math.max(0.25f, Math.min(0.85f, pulseAlpha));
        int cursorColor = withAlpha(ACCENT_BLUE, clampedPulse);

        if (rawText == null || rawText.isEmpty()) {
            SpannableStringBuilder emptySb = new SpannableStringBuilder("▍");
            emptySb.setSpan(new ForegroundColorSpan(cursorColor), 0, 1, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
            tv.setText(emptySb);
            return;
        }
        tv.setTextColor(textPrimary(lightTheme));

        String visible = rawText;
        boolean thinkOpen = false;
        int tOpen = visible.indexOf("<think>");
        if (tOpen >= 0) {
            int tClose = visible.indexOf("</think>", tOpen + 7);
            if (tClose >= 0) {
                visible = (visible.substring(0, tOpen) + visible.substring(tClose + 8)).trim();
            } else {
                thinkOpen = true;
                visible = visible.substring(0, tOpen).trim();
            }
        }

        visible = normalizeMarkdownText(visible);
        SpannableStringBuilder ssb = new SpannableStringBuilder();
        if (thinkOpen && visible.isEmpty()) {
            int ts = ssb.length();
            ssb.append("Thinking…");
            ssb.setSpan(new ForegroundColorSpan(textSecondary(lightTheme)), ts, ssb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
            ssb.setSpan(new StyleSpan(Typeface.ITALIC), ts, ssb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
        } else {
            ssb = buildStyledProse(visible, lightTheme, true);
            applyTailFade(ssb, textPrimary(lightTheme));
        }
        int cs = ssb.length();
        ssb.append(" ▍");
        ssb.setSpan(new ForegroundColorSpan(cursorColor), cs, ssb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
        tv.setText(ssb);
    }

    private static int withAlpha(int rgbColor, float alpha) {
        int a = Math.max(0, Math.min(255, Math.round(alpha * 255f)));
        return Color.argb(a, Color.red(rgbColor), Color.green(rgbColor), Color.blue(rgbColor));
    }

    private static void applyTailFade(SpannableStringBuilder ssb, int baseColor) {
        final float[] tailAlphas = new float[]{0.28f, 0.42f, 0.56f, 0.70f, 0.82f, 0.92f};
        int end = ssb.length();
        int step = 0;
        while (end > 0 && step < tailAlphas.length) {
            int start = end - 1;
            while (start > 0) {
                char c = ssb.charAt(start);
                int t = Character.getType(c);
                if (Character.isLowSurrogate(c)
                        || t == Character.NON_SPACING_MARK
                        || t == Character.COMBINING_SPACING_MARK
                        || t == Character.ENCLOSING_MARK) {
                    start--;
                } else {
                    break;
                }
            }
            char head = ssb.charAt(start);
            if (head == '\n') break;
            if (!Character.isWhitespace(head)) {
                ssb.setSpan(
                        new ForegroundColorSpan(withAlpha(baseColor, tailAlphas[step])),
                        start, end, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                step++;
            }
            end = start;
        }
    }

    private static SpannableStringBuilder buildStyledParagraph(
            Context ctx, String prose, boolean lightTheme, boolean isStreaming) {
        SpannableStringBuilder ssb = new SpannableStringBuilder();
        String[] lines = prose.split("\n", -1);
        int bulletFirst = dp(ctx, 8);
        int bulletRest = dp(ctx, 20);
        int clauseRest = dp(ctx, 18);

        for (int li = 0; li < lines.length; li++) {
            String line = lines[li];
            int lineStart = ssb.length();
            int leadSpaces = 0;
            while (leadSpaces < line.length() && line.charAt(leadSpaces) == ' ') leadSpaces++;
            String trimmed = line.substring(leadSpaces);

            boolean isBullet = false;
            boolean isClause = false;
            int bulletDepth = Math.min(2, leadSpaces / 2);

            if (trimmed.startsWith("- ") || trimmed.startsWith("* ") || trimmed.startsWith("+ ") || trimmed.startsWith("• ")) {
                isBullet = true;
                line = "• " + trimmed.substring(2).trim();
            } else {
                Matcher om = ORDERED_LIST_PREFIX.matcher(trimmed);
                if (om.matches()) {
                    isClause = true;
                    String prefix = om.group(1);
                    String body = om.group(2);
                    int pStart = ssb.length();
                    ssb.append(prefix).append(' ');
                    ssb.setSpan(new StyleSpan(Typeface.BOLD), pStart, pStart + prefix.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    appendInlineFormatted(ssb, body, lightTheme, isStreaming && (li == lines.length - 1));
                    int lineEnd = ssb.length();
                    if (lineEnd > lineStart) {
                        int indentFirst = bulletDepth * dp(ctx, 10);
                        ssb.setSpan(new LeadingMarginSpan.Standard(indentFirst, indentFirst + clauseRest),
                                lineStart, lineEnd, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    }
                    if (li + 1 < lines.length) ssb.append('\n');
                    continue;
                }
            }

            appendInlineFormatted(ssb, line, lightTheme, isStreaming && (li == lines.length - 1));
            int lineEnd = ssb.length();
            if (isBullet && lineEnd > lineStart) {
                int extra = bulletDepth * dp(ctx, 10);
                ssb.setSpan(new LeadingMarginSpan.Standard(bulletFirst + extra, bulletRest + extra),
                        lineStart, lineEnd, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
            } else if (isClause && lineEnd > lineStart) {
                ssb.setSpan(new LeadingMarginSpan.Standard(0, clauseRest),
                        lineStart, lineEnd, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
            }
            if (li + 1 < lines.length) ssb.append('\n');
        }
        return ssb;
    }

    private static SpannableStringBuilder buildStyledProse(String prose, boolean lightTheme, boolean isStreaming) {
        SpannableStringBuilder ssb = new SpannableStringBuilder();
        String cleanedProse = preprocessHtmlInProse(prose);
        String[] lines = cleanedProse.split("\n", -1);
        for (int li = 0; li < lines.length; li++) {
            String line = lines[li];
            int lineStart = ssb.length();
            float scale = 1.0f;
            boolean forceBold = false;
            boolean isQuote = false;

            int leadSpaces = 0;
            while (leadSpaces < line.length() && line.charAt(leadSpaces) == ' ') leadSpaces++;
            String trimmed = line.substring(leadSpaces);

            if (trimmed.startsWith("#")) {
                int hashes = parseHeadingLevel(trimmed);
                if (hashes > 0) {
                    line = trimmed.substring(hashes + 1).trim();
                    forceBold = true;
                    switch (hashes) {
                        case 1: scale = 1.24f; break;
                        case 2: scale = 1.15f; break;
                        case 3: scale = 1.08f; break;
                        default: scale = 1.04f; break;
                    }
                }
            } else if (trimmed.startsWith("> ")) {
                line = trimmed.substring(2);
                isQuote = true;
            } else if (trimmed.startsWith("- ") || trimmed.startsWith("* ") || trimmed.startsWith("+ ")) {
                String indent = (leadSpaces >= 2) ? "   " : "";
                line = indent + "• " + trimmed.substring(2);
            }

            appendInlineFormatted(ssb, line, lightTheme, isStreaming && (li == lines.length - 1));
            int lineEnd = ssb.length();
            if (forceBold && lineEnd > lineStart) {
                ssb.setSpan(new StyleSpan(Typeface.BOLD), lineStart, lineEnd, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                ssb.setSpan(new RelativeSizeSpan(scale), lineStart, lineEnd, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
            } else if (isQuote && lineEnd > lineStart) {
                ssb.setSpan(new ForegroundColorSpan(textSecondary(lightTheme)), lineStart, lineEnd, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                ssb.setSpan(new StyleSpan(Typeface.ITALIC), lineStart, lineEnd, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
            }
            if (li + 1 < lines.length) ssb.append('\n');
        }
        return ssb;
    }

    private static void appendInlineFormatted(
            SpannableStringBuilder ssb, String line, boolean lightTheme, boolean allowUnclosedTail) {
        int i = 0;
        int n = line.length();
        while (i < n) {
            char c = line.charAt(i);
            // Backslash escape for markdown punctuation: \* \_ \# \- \. \|
            if (c == '\\' && i + 1 < n) {
                char nx = line.charAt(i + 1);
                if (nx == '*' || nx == '_' || nx == '#' || nx == '-' || nx == '.' || nx == '|' || nx == '\\') {
                    ssb.append(nx);
                    i += 2;
                    continue;
                }
                if (nx == '(') {
                    int endM = line.indexOf("\\)", i + 2);
                    if (endM > i + 2) {
                        int s = ssb.length();
                        ssb.append(prettifyLatex(line.substring(i + 2, endM)));
                        ssb.setSpan(new StyleSpan(Typeface.ITALIC), s, ssb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                        i = endM + 2;
                        continue;
                    }
                }
                if (nx == '[') {
                    int endM = line.indexOf("\\]", i + 2);
                    if (endM > i + 2) {
                        int s = ssb.length();
                        ssb.append(prettifyLatex(line.substring(i + 2, endM)));
                        ssb.setSpan(new StyleSpan(Typeface.ITALIC), s, ssb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                        i = endM + 2;
                        continue;
                    }
                }
            }
            // $$...$$ or $...$ LaTeX math
            if (c == '$') {
                boolean dbl = (i + 1 < n && line.charAt(i + 1) == '$');
                String delim = dbl ? "$$" : "$";
                int from = i + delim.length();
                int endM = line.indexOf(delim, from);
                if (endM > from) {
                    String inner = line.substring(from, endM).trim();
                    if (!inner.isEmpty() && (dbl || !Character.isDigit(inner.charAt(0)) || inner.contains("\\"))) {
                        int s = ssb.length();
                        ssb.append(prettifyLatex(inner));
                        ssb.setSpan(new StyleSpan(Typeface.ITALIC), s, ssb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                        i = endM + delim.length();
                        continue;
                    }
                }
            }
            // [label](url) -> render label cleanly in accent blue
            if (c == '[') {
                int closeBr = line.indexOf(']', i + 1);
                if (closeBr > i + 1 && closeBr + 1 < n && line.charAt(closeBr + 1) == '(') {
                    int closePar = line.indexOf(')', closeBr + 2);
                    if (closePar > closeBr + 2) {
                        int s = ssb.length();
                        ssb.append(line.substring(i + 1, closeBr));
                        ssb.setSpan(new ForegroundColorSpan(ACCENT_BLUE), s, ssb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                        i = closePar + 1;
                        continue;
                    }
                }
            }
            // **bold** or __bold__
            if (i + 1 < n && ((c == '*' && line.charAt(i + 1) == '*') || (c == '_' && line.charAt(i + 1) == '_'))) {
                String marker = (c == '*') ? "**" : "__";
                int end = line.indexOf(marker, i + 2);
                if (end > i + 2) {
                    int s = ssb.length();
                    ssb.append(line.substring(i + 2, end));
                    ssb.setSpan(new StyleSpan(Typeface.BOLD), s, ssb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    i = end + 2;
                    continue;
                } else if (allowUnclosedTail && end < 0) {
                    int s = ssb.length();
                    ssb.append(line.substring(i + 2));
                    if (ssb.length() > s) {
                        ssb.setSpan(new StyleSpan(Typeface.BOLD), s, ssb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    }
                    break;
                }
            }
            // *italic* (only if non-space follows opening * and matching closing * exists)
            if (c == '*' && i + 1 < n && line.charAt(i + 1) != ' ' && line.charAt(i + 1) != '*') {
                int end = line.indexOf('*', i + 1);
                if (end > i + 1 && line.charAt(end - 1) != ' ') {
                    int s = ssb.length();
                    ssb.append(line.substring(i + 1, end));
                    ssb.setSpan(new StyleSpan(Typeface.ITALIC), s, ssb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    i = end + 1;
                    continue;
                }
            }
            // `inline code`
            if (c == '`') {
                int end = line.indexOf('`', i + 1);
                if (end > i + 1) {
                    int s = ssb.length();
                    ssb.append(line.substring(i + 1, end));
                    ssb.setSpan(new TypefaceSpan("monospace"), s, ssb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    ssb.setSpan(new BackgroundColorSpan(inlineCodeBg(lightTheme)), s, ssb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    i = end + 1;
                    continue;
                } else if (allowUnclosedTail && end < 0) {
                    int s = ssb.length();
                    ssb.append(line.substring(i + 1));
                    if (ssb.length() > s) {
                        ssb.setSpan(new TypefaceSpan("monospace"), s, ssb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                        ssb.setSpan(new BackgroundColorSpan(inlineCodeBg(lightTheme)), s, ssb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    }
                    break;
                }
            }
            ssb.append(c);
            i++;
        }
    }

    public static String prettifyLatex(String expr) {
        if (expr == null || expr.isEmpty()) return "";
        String s = expr.trim();
        s = LATEX_TEXT_PAT.matcher(s).replaceAll("$1");
        s = LATEX_FRAC_PAT.matcher(s).replaceAll("$1/$2");
        s = LATEX_SQRT_PAT.matcher(s).replaceAll("√($1)");
        return s.replace("\\times", "×")
                .replace("\\div", "÷")
                .replace("\\pm", "±")
                .replace("\\cdot", "·")
                .replace("\\leq", "≤")
                .replace("\\le", "≤")
                .replace("\\geq", "≥")
                .replace("\\ge", "≥")
                .replace("\\neq", "≠")
                .replace("\\ne", "≠")
                .replace("\\approx", "≈")
                .replace("\\infty", "∞")
                .replace("\\rightarrow", "→")
                .replace("\\leftarrow", "←")
                .replace("\\to", "→")
                .replace("\\%", "%")
                .replace("\\,", " ")
                .replace("{", "")
                .replace("}", "")
                .trim();
    }

    private static TextView makeBodyView(Context ctx, String txt, boolean isStreaming, boolean lightTheme) {
        TextView tv = new TextView(ctx);
        tv.setText(txt);
        tv.setTextColor(textPrimary(lightTheme));
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        tv.setLineSpacing(dp(ctx, 3), 1.18f);
        tv.setTextIsSelectable(!isStreaming);
        return tv;
    }

    private static String unescapeHtmlEntities(String s) {
        if (s == null || s.isEmpty()) return "";
        return s.replace("&nbsp;", " ")
                .replace("&amp;", "&")
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&quot;", "\"")
                .replace("&#39;", "'")
                .replace("&apos;", "'");
    }

    public static String convertLatexTabularToHtml(String raw) {
        if (raw == null || !raw.contains("\\begin{tabular")) return raw == null ? "" : raw;
        Matcher m = LATEX_TABULAR_PAT.matcher(raw);
        StringBuffer sb = new StringBuffer();
        while (m.find()) {
            String body = m.group(1);
            String[] rawRows = body.split("(?m)(?:\\\\\\\\|(?<!\\\\)\\\\(?=\\s*(?:\\r?\\n|$)))");
            List<List<String[]>> parsedRows = new ArrayList<>();
            int maxCols = 0;
            boolean hasMidRule = false;
            int nonEmptySeen = 0;
            for (String r : rawRows) {
                boolean rowHadRule = r.contains("\\hline") || r.contains("\\midrule");
                String cleanedRow = r.replaceAll("(?is)\\\\(?:hline|toprule|midrule|bottomrule)\\b", "")
                        .replaceAll("(?is)\\\\cline\\{[^}]*\\}", "")
                        .trim();
                if (cleanedRow.isEmpty()) {
                    if (nonEmptySeen == 1 && rowHadRule) hasMidRule = true;
                    continue;
                }
                if (nonEmptySeen == 1 && rowHadRule) hasMidRule = true;
                nonEmptySeen++;
                String[] cols = cleanedRow.split("(?<!\\\\)&", -1);
                List<String[]> cells = new ArrayList<>(cols.length);
                int colCount = 0;
                for (String col : cols) {
                    String cell = col.trim();
                    String spanAttr = "";
                    int span = 1;
                    Matcher mc = LATEX_MULTICOL_PAT.matcher(cell);
                    if (mc.find()) {
                        try {
                            span = Math.max(1, Math.min(16, Integer.parseInt(mc.group(1))));
                            spanAttr = " colspan=\"" + span + "\"";
                        } catch (NumberFormatException ignored) {}
                        cell = mc.group(2).trim();
                    }
                    cell = cell.replaceAll("(?is)</?(?:td|th|tr|table)\\b[^>]*/?>", "")
                            .replaceAll("(?is)\\\\textbf\\{([^}]*)\\}", "**$1**")
                            .replaceAll("(?is)\\\\textit\\{([^}]*)\\}", "*$1*")
                            .replace("\\&", "&")
                            .replace("&", "&amp;")
                            .replace("<", "&lt;")
                            .replace(">", "&gt;")
                            .trim();
                    cells.add(new String[]{spanAttr, cell});
                    colCount += span;
                }
                if (colCount > maxCols) maxCols = colCount;
                parsedRows.add(cells);
            }
            if (parsedRows.isEmpty()) {
                m.appendReplacement(sb, "");
                continue;
            }
            boolean firstRowIsHeader = (maxCols >= 3) || hasMidRule;
            StringBuilder html = new StringBuilder("\n<table>");
            for (int rIdx = 0; rIdx < parsedRows.size(); rIdx++) {
                String tag = (rIdx == 0 && firstRowIsHeader) ? "th" : "td";
                html.append("<tr>");
                for (String[] cell : parsedRows.get(rIdx)) {
                    html.append("<").append(tag).append(cell[0]).append(">")
                            .append(cell[1])
                            .append("</").append(tag).append(">");
                }
                html.append("</tr>");
            }
            html.append("</table>\n");
            m.appendReplacement(sb, Matcher.quoteReplacement(html.toString()));
        }
        m.appendTail(sb);
        return sb.toString();
    }

    public static String normalizeMarkdownText(String raw) {
        if (raw == null || raw.isEmpty()) return "";
        String t = raw.trim();
        t = BBOX_TAG_PAT.matcher(t).replaceAll("");
        t = convertLatexTabularToHtml(t);
        String low = t.toLowerCase(Locale.US);
        if (low.startsWith("```markdown\n") || low.startsWith("```markdown\r\n")
                || low.startsWith("```md\n") || low.startsWith("```md\r\n")) {
            int nl = t.indexOf('\n');
            if (nl >= 0) {
                t = t.substring(nl + 1);
                if (t.endsWith("```")) {
                    t = t.substring(0, t.length() - 3);
                }
                t = t.trim();
            }
        }
        return t.replaceAll("(?i)<br\\s*/?>", "\n").trim();
    }
}
