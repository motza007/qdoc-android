package com.qtensor.ocr;

import android.app.Activity;
import android.content.ClipData;
import android.content.Intent;
import android.database.Cursor;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.pdf.PdfRenderer;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.ParcelFileDescriptor;
import android.provider.OpenableColumns;
import android.text.TextUtils;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Minimal all-in-one PDF utility screen:
 * Tab 0: Merge multiple PDFs (reorderable)
 * Tab 1: Split / Extract specific page ranges
 * Tab 2: Compress PDF (Small / Balanced / Crisp)
 * All outputs offer Save, Share, or OCR ต่อ.
 */
public class PdfToolsActivity extends Activity {

    public static final String EXTRA_INITIAL_TAB = "extra_initial_tab";

    private static final int REQ_PICK_MERGE_PDFS = 301;
    private static final int REQ_PICK_SINGLE_PDF = 302;
    private static final int REQ_SAVE_OUT_PDF = 303;

    private static final int TEXT_PRIMARY = 0xFF0F172A;
    private static final int TEXT_SECONDARY = 0xFF64748B;
    private static final int ACCENT_BLUE = 0xFF2563EB;
    private static final int ACCENT_EMERALD = 0xFF059669;
    private static final int ACCENT_RED = 0xFFDC2626;
    private static final int BG_SOFT = 0xFFF1F5F9;

    private static final class PdfEntry {
        final File file;
        final String name;
        final int pageCount;
        final long byteSize;

        PdfEntry(File file, String name, int pageCount, long byteSize) {
            this.file = file;
            this.name = name;
            this.pageCount = pageCount;
            this.byteSize = byteSize;
        }
    }

    private int activeTab = 0; // 0=Merge, 1=Split, 2=Compress
    private final List<PdfEntry> mergeList = new ArrayList<>();
    private PdfEntry singleEntry = null;
    private String splitRangeText = "";
    private EditText splitRangeEtRef = null;
    private int compressPreset = 1; // 0=Small, 1=Balanced, 2=Crisp

    private boolean isProcessing = false;
    private int progDone = 0;
    private int progTotal = 0;
    private File outputPdfFile = null;
    private int outputPageCount = 0;
    private long outputSourceBytes = 0;

    private int copySeq = 0;
    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private final Handler mainHandler = new Handler(Looper.getMainLooper());

    private LinearLayout contentContainer;
    private LinearLayout bottomDock;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        int reqTab = getIntent() != null ? getIntent().getIntExtra(EXTRA_INITIAL_TAB, 0) : 0;
        if (reqTab >= 0 && reqTab <= 2) {
            activeTab = reqTab;
        }

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackground(LiquidGlass.canvasBackdrop(true));
        root.setFitsSystemWindows(true);

        // Top Header
        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.HORIZONTAL);
        topBar.setGravity(Gravity.CENTER_VERTICAL);
        topBar.setPadding(dp(14), dp(12), dp(14), dp(8));

        TextView backBtn = makePillText("← กลับ", BG_SOFT, TEXT_PRIMARY);
        backBtn.setOnClickListener(v -> finish());
        topBar.addView(backBtn);

        TextView titleTv = new TextView(this);
        titleTv.setText(activeTab == 0 ? "รวม PDF" : (activeTab == 1 ? "แยกหน้า PDF" : "ย่อขนาด PDF"));
        titleTv.setTextColor(TEXT_PRIMARY);
        titleTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 17f);
        titleTv.setTypeface(Typeface.DEFAULT_BOLD);
        titleTv.setGravity(Gravity.CENTER);
        titleTv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        topBar.addView(titleTv);

        View spacer = new View(this);
        spacer.setLayoutParams(new LinearLayout.LayoutParams(dp(58), 1));
        topBar.addView(spacer);
        root.addView(topBar);

        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.setLayoutParams(new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));
        contentContainer = new LinearLayout(this);
        contentContainer.setOrientation(LinearLayout.VERTICAL);
        contentContainer.setPadding(dp(16), dp(6), dp(16), dp(20));
        scroll.addView(contentContainer);
        root.addView(scroll);

        bottomDock = new LinearLayout(this);
        bottomDock.setOrientation(LinearLayout.VERTICAL);
        bottomDock.setPadding(dp(16), dp(8), dp(16), dp(14));
        root.addView(bottomDock);

        setContentView(root);
        renderUi();
    }

    @Override
    protected void onDestroy() {
        executor.shutdownNow();
        super.onDestroy();
    }

    private int dp(int v) {
        return LiquidGlass.dp(this, v);
    }

    private TextView makePillText(String label, int bgCol, int textCol) {
        TextView tv = new TextView(this);
        tv.setText(label);
        tv.setTextColor(textCol);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
        tv.setTypeface(Typeface.DEFAULT_BOLD);
        tv.setBackground(LiquidGlass.solidPill(this, 12, bgCol));
        tv.setPadding(dp(12), dp(7), dp(12), dp(7));
        return tv;
    }

    private LinearLayout makeCardBox() {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setBackground(LiquidGlass.surface(this, 16, true, 0, false));
        box.setPadding(dp(14), dp(14), dp(14), dp(14));
        return box;
    }

    private void syncSplitRangeFromInput() {
        if (splitRangeEtRef != null) {
            splitRangeText = splitRangeEtRef.getText().toString();
        }
    }

    private LinearLayout buildDoneCard() {
        LinearLayout doneCard = new LinearLayout(this);
        doneCard.setOrientation(LinearLayout.VERTICAL);
        doneCard.setBackground(LiquidGlass.surface(this, 16, true, ACCENT_EMERALD, false));
        doneCard.setPadding(dp(14), dp(14), dp(14), dp(14));

        LinearLayout headerRow = new LinearLayout(this);
        headerRow.setOrientation(LinearLayout.HORIZONTAL);
        headerRow.setGravity(Gravity.CENTER_VERTICAL);

        FrameLayout okWell = LiquidGlass.iconWell(this, R.drawable.ic_lg_check, 36, 18, ACCENT_EMERALD, true);
        LinearLayout.LayoutParams owLp = new LinearLayout.LayoutParams(dp(36), dp(36));
        owLp.rightMargin = dp(10);
        okWell.setLayoutParams(owLp);
        headerRow.addView(okWell);

        LinearLayout titleCol = new LinearLayout(this);
        titleCol.setOrientation(LinearLayout.VERTICAL);
        titleCol.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        TextView okTitle = new TextView(this);
        okTitle.setText(activeTab == 0 ? "รวม PDF สำเร็จ" : (activeTab == 1 ? "แยกหน้า PDF สำเร็จ" : "ย่อขนาด PDF สำเร็จ"));
        okTitle.setTextColor(ACCENT_EMERALD);
        okTitle.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14.5f);
        okTitle.setTypeface(Typeface.DEFAULT_BOLD);
        titleCol.addView(okTitle);

        double outMb = outputPdfFile.length() / (1024.0 * 1024.0);
        String infoStr;
        if (activeTab == 2 && outputSourceBytes > 0) {
            double inMb = outputSourceBytes / (1024.0 * 1024.0);
            long diffPct = Math.round((1.0 - ((double) outputPdfFile.length() / (double) outputSourceBytes)) * 100.0);
            infoStr = String.format(Locale.US, "%s · %d หน้า\nขนาด: %.2f MB → %.2f MB (%s%d%%)",
                    outputPdfFile.getName(), outputPageCount, inMb, outMb, diffPct >= 0 ? "-" : "+", Math.abs(diffPct));
        } else {
            infoStr = String.format(Locale.US, "%s · %d หน้า · %.2f MB",
                    outputPdfFile.getName(), outputPageCount, outMb);
        }
        TextView okInfo = new TextView(this);
        okInfo.setText(infoStr);
        okInfo.setTextColor(TEXT_SECONDARY);
        okInfo.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
        okInfo.setPadding(0, dp(2), 0, 0);
        titleCol.addView(okInfo);
        headerRow.addView(titleCol);

        headerRow.addView(makeVectorSquare(R.drawable.ic_close, BG_SOFT, TEXT_SECONDARY, true, v -> {
            outputPdfFile = null;
            renderUi();
        }));

        LinearLayout.LayoutParams hrLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        hrLp.bottomMargin = dp(12);
        headerRow.setLayoutParams(hrLp);
        doneCard.addView(headerRow);

        doneCard.addView(LiquidGlass.buildResultActionRow(
                this,
                v -> launchSavePdf(),
                v -> shareOutputPdf(),
                null,
                0,
                null));
        return doneCard;
    }

    private void renderUi() {
        syncSplitRangeFromInput();
        splitRangeEtRef = null;
        contentContainer.removeAllViews();
        bottomDock.removeAllViews();

        if (activeTab == 0) {
            renderMergeTab();
        } else if (activeTab == 1) {
            renderSplitTab();
        } else {
            renderCompressTab();
        }

        if (!isProcessing && outputPdfFile != null && outputPdfFile.exists()) {
            LinearLayout doneCard = buildDoneCard();
            LinearLayout.LayoutParams dcLp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            dcLp.bottomMargin = bottomDock.getChildCount() > 0 ? dp(8) : 0;
            doneCard.setLayoutParams(dcLp);
            bottomDock.addView(doneCard, 0);
            bottomDock.setVisibility(View.VISIBLE);
        }

        if (isProcessing) {
            bottomDock.setVisibility(View.VISIBLE);
            ProgressBar pb = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
            pb.setMax(Math.max(1, progTotal));
            pb.setProgress(progDone);
            LinearLayout.LayoutParams pbLp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(8));
            pbLp.bottomMargin = dp(6);
            pb.setLayoutParams(pbLp);
            bottomDock.addView(pb);

            TextView progTv = new TextView(this);
            progTv.setText(String.format(Locale.US, "กำลังประมวลผลหน้า %d / %d...", progDone, progTotal));
            progTv.setTextColor(TEXT_SECONDARY);
            progTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
            progTv.setGravity(Gravity.CENTER);
            bottomDock.addView(progTv);
        }
    }

    private void renderMergeTab() {
        if (mergeList.isEmpty()) {
            LinearLayout empty = makeCardBox();
            empty.setGravity(Gravity.CENTER_HORIZONTAL);
            empty.setPadding(dp(18), dp(24), dp(18), dp(20));

            FrameLayout emptyWell = LiquidGlass.iconWell(this, R.drawable.ic_lg_merge, 48, 24, ACCENT_BLUE, true);
            LinearLayout.LayoutParams ewLp = new LinearLayout.LayoutParams(dp(48), dp(48));
            ewLp.bottomMargin = dp(12);
            emptyWell.setLayoutParams(ewLp);
            empty.addView(emptyWell);

            TextView t = new TextView(this);
            t.setText("รวม PDF หลายไฟล์เป็นไฟล์เดียว");
            t.setTextColor(TEXT_PRIMARY);
            t.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 15.5f);
            t.setTypeface(Typeface.DEFAULT_BOLD);
            empty.addView(t);

            TextView s = new TextView(this);
            s.setText("เลือกไฟล์ PDF ตั้งแต่ 2 ไฟล์ขึ้นไป จัดลำดับขึ้น-ลง แล้วรวมเป็นไฟล์เดียว");
            s.setTextColor(TEXT_SECONDARY);
            s.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
            s.setGravity(Gravity.CENTER);
            s.setPadding(0, dp(6), 0, dp(16));
            empty.addView(s);

            LinearLayout pickBtn = LiquidGlass.vectorActionPill(
                    this, R.drawable.ic_plus, "เลือกไฟล์ PDF (เลือกได้หลายไฟล์)",
                    ACCENT_BLUE, Color.WHITE, v -> pickMergePdfs());
            pickBtn.setLayoutParams(new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(46)));
            empty.addView(pickBtn);

            contentContainer.addView(empty);
            bottomDock.setVisibility(View.GONE);
            return;
        }

        int sumPages = 0;
        for (PdfEntry e : mergeList) sumPages += e.pageCount;

        LinearLayout metaRow = new LinearLayout(this);
        metaRow.setOrientation(LinearLayout.HORIZONTAL);
        metaRow.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams mrLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        mrLp.bottomMargin = dp(10);
        metaRow.setLayoutParams(mrLp);

        TextView countTv = new TextView(this);
        countTv.setText(String.format(Locale.US, "%d ไฟล์ · รวม %d หน้า", mergeList.size(), sumPages));
        countTv.setTextColor(TEXT_PRIMARY);
        countTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13f);
        countTv.setTypeface(Typeface.DEFAULT_BOLD);
        countTv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        metaRow.addView(countTv);

        TextView clearBtn = makePillText("ล้าง", 0xFFFEF2F2, ACCENT_RED);
        clearBtn.setOnClickListener(v -> {
            if (!isProcessing) {
                mergeList.clear();
                outputPdfFile = null;
                renderUi();
            }
        });
        metaRow.addView(clearBtn);
        contentContainer.addView(metaRow);

        for (int i = 0; i < mergeList.size(); i++) {
            final int idx = i;
            PdfEntry e = mergeList.get(i);
            LinearLayout card = new LinearLayout(this);
            card.setOrientation(LinearLayout.HORIZONTAL);
            card.setGravity(Gravity.CENTER_VERTICAL);
            card.setBackground(LiquidGlass.surface(this, 14, true, 0, false));
            card.setPadding(dp(12), dp(10), dp(10), dp(10));
            LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            clp.bottomMargin = dp(8);
            card.setLayoutParams(clp);

            LinearLayout info = new LinearLayout(this);
            info.setOrientation(LinearLayout.VERTICAL);
            info.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

            TextView badge = new TextView(this);
            badge.setText(String.format(Locale.US, "ไฟล์ #%d · %d หน้า", idx + 1, e.pageCount));
            badge.setTextColor(ACCENT_BLUE);
            badge.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
            badge.setTypeface(Typeface.DEFAULT_BOLD);
            info.addView(badge);

            TextView nameTv = new TextView(this);
            nameTv.setText(String.format(Locale.US, "%s (%.2f MB)", e.name, e.byteSize / (1024.0 * 1024.0)));
            nameTv.setTextColor(TEXT_PRIMARY);
            nameTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
            nameTv.setSingleLine(true);
            nameTv.setEllipsize(TextUtils.TruncateAt.MIDDLE);
            info.addView(nameTv);
            card.addView(info);

            card.addView(makeVectorSquare(R.drawable.ic_arrow_up, BG_SOFT, TEXT_PRIMARY,
                    idx > 0 && !isProcessing, v -> moveMergeItem(idx, idx - 1)));
            card.addView(makeVectorSquare(R.drawable.ic_arrow_down, BG_SOFT, TEXT_PRIMARY,
                    idx + 1 < mergeList.size() && !isProcessing, v -> moveMergeItem(idx, idx + 1)));
            card.addView(makeVectorSquare(R.drawable.ic_close, 0xFFFEF2F2, ACCENT_RED,
                    !isProcessing, v -> {
                        mergeList.remove(idx);
                        outputPdfFile = null;
                        renderUi();
                    }));
            contentContainer.addView(card);
        }

        if (!isProcessing) {
            bottomDock.setVisibility(View.VISIBLE);
            LinearLayout dockRow = new LinearLayout(this);
            dockRow.setOrientation(LinearLayout.HORIZONTAL);

            LinearLayout addBtn = LiquidGlass.vectorActionPill(
                    this, R.drawable.ic_plus, "เพิ่ม PDF",
                    BG_SOFT, TEXT_PRIMARY, v -> pickMergePdfs());
            addBtn.setLayoutParams(new LinearLayout.LayoutParams(0, dp(46), 0.9f));
            dockRow.addView(addBtn);

            View gap = new View(this);
            gap.setLayoutParams(new LinearLayout.LayoutParams(dp(8), 1));
            dockRow.addView(gap);

            final int totalPagesFinal = sumPages;
            LinearLayout mergeBtn = LiquidGlass.vectorActionPill(
                    this, R.drawable.ic_lg_merge,
                    String.format(Locale.US, "รวม PDF (%d หน้า)", totalPagesFinal),
                    ACCENT_EMERALD, Color.WHITE, v -> startMergePdf());
            mergeBtn.setLayoutParams(new LinearLayout.LayoutParams(0, dp(46), 1.5f));
            dockRow.addView(mergeBtn);
            bottomDock.addView(dockRow);
        }
    }

    private void renderSplitTab() {
        if (singleEntry == null) {
            renderSinglePdfPrompt("แยกเฉพาะหน้าที่ต้องการออกจาก PDF", "เลือกไฟล์ PDF แล้วระบุช่วงหน้า เช่น 1-3, 5 เพื่อสร้างไฟล์ใหม่");
            return;
        }
        renderSelectedSingleCard();

        LinearLayout card = makeCardBox();
        LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        clp.bottomMargin = dp(10);
        card.setLayoutParams(clp);

        TextView lbl = new TextView(this);
        lbl.setText("ระบุหน้าที่ต้องการแยก (เช่น 1-3 หรือ 1,4,6)");
        lbl.setTextColor(TEXT_PRIMARY);
        lbl.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13f);
        lbl.setTypeface(Typeface.DEFAULT_BOLD);
        lbl.setPadding(0, 0, 0, dp(8));
        card.addView(lbl);

        EditText et = new EditText(this);
        et.setSingleLine(true);
        et.setText(splitRangeText.isEmpty()
                ? (singleEntry.pageCount <= 1 ? "1" : ("1-" + singleEntry.pageCount))
                : splitRangeText);
        et.setTextColor(TEXT_PRIMARY);
        et.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14f);
        et.setBackground(LiquidGlass.surface(this, 10, true, 0, false));
        et.setPadding(dp(12), dp(10), dp(12), dp(10));
        splitRangeEtRef = et;
        card.addView(et);

        contentContainer.addView(card);

        if (!isProcessing) {
            bottomDock.setVisibility(View.VISIBLE);
            LinearLayout runBtn = LiquidGlass.vectorActionPill(
                    this, R.drawable.ic_lg_split, "แยกหน้าที่เลือกเป็น PDF",
                    ACCENT_EMERALD, Color.WHITE, v -> startSplitPdf());
            runBtn.setLayoutParams(new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(46)));
            bottomDock.addView(runBtn);
        }
    }

    private void renderCompressTab() {
        if (singleEntry == null) {
            renderSinglePdfPrompt("ย่อขนาดไฟล์ PDF", "ลดขนาดไฟล์ PDF ให้เล็กลงสำหรับส่ง LINE / Email / อัปโหลดเอกสาร");
            return;
        }
        renderSelectedSingleCard();

        LinearLayout card = makeCardBox();
        TextView lbl = new TextView(this);
        lbl.setText("ระดับการบีบอัด");
        lbl.setTextColor(TEXT_PRIMARY);
        lbl.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13f);
        lbl.setTypeface(Typeface.DEFAULT_BOLD);
        lbl.setPadding(0, 0, 0, dp(10));
        card.addView(lbl);

        LinearLayout seg = new LinearLayout(this);
        seg.setOrientation(LinearLayout.HORIZONTAL);
        seg.setBackground(LiquidGlass.segmentedTrack(this, 12, true));
        seg.setPadding(dp(4), dp(4), dp(4), dp(4));

        String[] names = new String[]{"เล็กมาก", "สมดุล · แนะนำ", "คมชัด"};
        for (int i = 0; i < names.length; i++) {
            final int idx = i;
            boolean sel = (compressPreset == i);
            TextView tv = new TextView(this);
            tv.setText(names[i]);
            tv.setGravity(Gravity.CENTER);
            tv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
            tv.setTypeface(sel ? Typeface.DEFAULT_BOLD : Typeface.DEFAULT);
            tv.setTextColor(sel ? TEXT_PRIMARY : TEXT_SECONDARY);
            if (sel) tv.setBackground(LiquidGlass.segmentedThumb(this, 9, true));
            tv.setPadding(dp(6), dp(9), dp(6), dp(9));
            tv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
            tv.setOnClickListener(v -> {
                if (isProcessing) return;
                compressPreset = idx;
                outputPdfFile = null;
                renderUi();
            });
            seg.addView(tv);
        }
        card.addView(seg);

        String[] hints = new String[]{
                "ขนาดไฟล์เล็กสุด เหมาะสำหรับอัปโหลดเว็บที่จำกัดขนาดเข้มงวด (1240 px)",
                "ไฟล์เล็กลงมากแต่อ่านตัวหนังสือชัดปกติ (1654 px)",
                "รักษาความคมชัดสูง พร้อมลดความฟุ่มเฟือยในไฟล์ (2100 px)"
        };
        TextView hintTv = new TextView(this);
        hintTv.setText(hints[compressPreset]);
        hintTv.setTextColor(TEXT_SECONDARY);
        hintTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11.5f);
        hintTv.setPadding(0, dp(8), 0, 0);
        card.addView(hintTv);

        contentContainer.addView(card);

        if (!isProcessing) {
            bottomDock.setVisibility(View.VISIBLE);
            LinearLayout runBtn = LiquidGlass.vectorActionPill(
                    this, R.drawable.ic_lg_compress, "ย่อขนาด PDF",
                    ACCENT_EMERALD, Color.WHITE, v -> startCompressPdf());
            runBtn.setLayoutParams(new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(46)));
            bottomDock.addView(runBtn);
        }
    }

    private void renderSinglePdfPrompt(String title, String sub) {
        LinearLayout empty = makeCardBox();
        empty.setGravity(Gravity.CENTER_HORIZONTAL);
        empty.setPadding(dp(18), dp(24), dp(18), dp(20));

        int wellRes = (activeTab == 1) ? R.drawable.ic_lg_split : R.drawable.ic_lg_compress;
        int wellAccent = (activeTab == 1) ? ACCENT_EMERALD : 0xFFD97706;
        FrameLayout emptyWell = LiquidGlass.iconWell(this, wellRes, 48, 24, wellAccent, true);
        LinearLayout.LayoutParams ewLp = new LinearLayout.LayoutParams(dp(48), dp(48));
        ewLp.bottomMargin = dp(12);
        emptyWell.setLayoutParams(ewLp);
        empty.addView(emptyWell);

        TextView t = new TextView(this);
        t.setText(title);
        t.setTextColor(TEXT_PRIMARY);
        t.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 15.5f);
        t.setTypeface(Typeface.DEFAULT_BOLD);
        empty.addView(t);

        TextView s = new TextView(this);
        s.setText(sub);
        s.setTextColor(TEXT_SECONDARY);
        s.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
        s.setGravity(Gravity.CENTER);
        s.setPadding(0, dp(6), 0, dp(16));
        empty.addView(s);

        LinearLayout pickBtn = LiquidGlass.vectorActionPill(
                this, R.drawable.ic_lg_file, "เลือกไฟล์ PDF",
                ACCENT_BLUE, Color.WHITE, v -> pickSinglePdf());
        pickBtn.setLayoutParams(new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(46)));
        empty.addView(pickBtn);

        contentContainer.addView(empty);
        bottomDock.setVisibility(View.GONE);
    }

    private void renderSelectedSingleCard() {
        LinearLayout card = makeCardBox();
        card.setOrientation(LinearLayout.HORIZONTAL);
        card.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        clp.bottomMargin = dp(10);
        card.setLayoutParams(clp);

        LinearLayout info = new LinearLayout(this);
        info.setOrientation(LinearLayout.VERTICAL);
        info.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        TextView nameTv = new TextView(this);
        nameTv.setText(singleEntry.name);
        nameTv.setTextColor(TEXT_PRIMARY);
        nameTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13.5f);
        nameTv.setTypeface(Typeface.DEFAULT_BOLD);
        nameTv.setSingleLine(true);
        nameTv.setEllipsize(TextUtils.TruncateAt.MIDDLE);
        info.addView(nameTv);

        TextView metaTv = new TextView(this);
        metaTv.setText(String.format(Locale.US, "%d หน้า · %.2f MB",
                singleEntry.pageCount, singleEntry.byteSize / (1024.0 * 1024.0)));
        metaTv.setTextColor(TEXT_SECONDARY);
        metaTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
        info.addView(metaTv);
        card.addView(info);

        TextView chgBtn = makePillText("เปลี่ยนไฟล์", 0xFFEFF6FF, ACCENT_BLUE);
        chgBtn.setOnClickListener(v -> {
            if (!isProcessing) pickSinglePdf();
        });
        card.addView(chgBtn);

        contentContainer.addView(card);
    }

    private FrameLayout makeVectorSquare(int iconRes, int bgCol, int iconTint,
                                         boolean enabled, View.OnClickListener onClick) {
        FrameLayout btn = LiquidGlass.vectorIconSquare(this, iconRes, 32, 16, bgCol, iconTint, enabled, onClick);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(dp(32), dp(32));
        lp.leftMargin = dp(4);
        btn.setLayoutParams(lp);
        return btn;
    }

    private void moveMergeItem(int from, int to) {
        if (from < 0 || from >= mergeList.size() || to < 0 || to >= mergeList.size() || from == to) return;
        PdfEntry item = mergeList.remove(from);
        mergeList.add(to, item);
        outputPdfFile = null;
        renderUi();
    }

    private void pickMergePdfs() {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("application/pdf");
        i.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
        startActivityForResult(i, REQ_PICK_MERGE_PDFS);
    }

    private void pickSinglePdf() {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("application/pdf");
        startActivityForResult(i, REQ_PICK_SINGLE_PDF);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK || data == null) return;

        if (requestCode == REQ_PICK_MERGE_PDFS) {
            List<Uri> uris = new ArrayList<>();
            ClipData clip = data.getClipData();
            if (clip != null && clip.getItemCount() > 0) {
                for (int i = 0; i < clip.getItemCount(); i++) {
                    Uri u = clip.getItemAt(i).getUri();
                    if (u != null) uris.add(u);
                }
            } else if (data.getData() != null) {
                uris.add(data.getData());
            }
            if (!uris.isEmpty()) importMergeUris(uris);
        } else if (requestCode == REQ_PICK_SINGLE_PDF && data.getData() != null) {
            importSingleUri(data.getData());
        } else if (requestCode == REQ_SAVE_OUT_PDF && data.getData() != null) {
            saveOutputToUri(data.getData());
        }
    }

    private PdfEntry loadPdfEntryFromUri(Uri uri) throws Exception {
        String name = queryDisplayName(uri, "document.pdf");
        File cacheFile = new File(getCacheDir(), "pdftool_src_" + (++copySeq) + ".pdf");
        try (InputStream in = getContentResolver().openInputStream(uri);
             FileOutputStream out = new FileOutputStream(cacheFile)) {
            if (in == null) throw new IllegalStateException("Cannot open PDF");
            byte[] buf = new byte[65536];
            int n;
            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
            out.flush();
        }
        int pages;
        try (ParcelFileDescriptor pfd = ParcelFileDescriptor.open(cacheFile, ParcelFileDescriptor.MODE_READ_ONLY);
             PdfRenderer renderer = new PdfRenderer(pfd)) {
            pages = renderer.getPageCount();
        }
        if (pages <= 0) throw new IllegalStateException("ไฟล์ PDF ไม่มีหน้าเอกสาร");
        return new PdfEntry(cacheFile, name, pages, cacheFile.length());
    }

    private void importMergeUris(List<Uri> uris) {
        outputPdfFile = null;
        executor.execute(() -> {
            List<PdfEntry> loaded = new ArrayList<>();
            for (Uri u : uris) {
                try {
                    loaded.add(loadPdfEntryFromUri(u));
                } catch (Exception e) {
                    mainHandler.post(() -> Toast.makeText(this, "เปิดไฟล์ไม่ได้: " + e.getMessage(), Toast.LENGTH_SHORT).show());
                }
            }
            if (!loaded.isEmpty()) {
                mainHandler.post(() -> {
                    mergeList.addAll(loaded);
                    renderUi();
                });
            }
        });
    }

    private void importSingleUri(Uri uri) {
        outputPdfFile = null;
        executor.execute(() -> {
            try {
                PdfEntry entry = loadPdfEntryFromUri(uri);
                mainHandler.post(() -> {
                    singleEntry = entry;
                    splitRangeText = entry.pageCount <= 1 ? "1" : ("1-" + entry.pageCount);
                    renderUi();
                });
            } catch (Exception e) {
                mainHandler.post(() -> Toast.makeText(this, "เปิดไฟล์ PDF ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    private void startMergePdf() {
        if (isProcessing || mergeList.isEmpty()) return;
        List<PdfImageBuilder.PdfPageSpec> specs = new ArrayList<>();
        for (PdfEntry e : mergeList) {
            for (int p = 0; p < e.pageCount; p++) {
                specs.add(new PdfImageBuilder.PdfPageSpec(e.file, p));
            }
        }
        String ts = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
        File outFile = new File(OcrShareProvider.getSharedDir(this), "QDoc_Merged_" + ts + ".pdf");
        runPdfSpecsBuild(specs, 1800, 84, outFile, 0);
    }

    private void startSplitPdf() {
        if (isProcessing || singleEntry == null) return;
        syncSplitRangeFromInput();
        List<Integer> pages = parsePdfPageRange(splitRangeText, singleEntry.pageCount);
        if (pages.isEmpty()) {
            Toast.makeText(this, "กรุณาระบุช่วงหน้าให้ถูกต้อง (1-" + singleEntry.pageCount + ")", Toast.LENGTH_SHORT).show();
            return;
        }
        List<PdfImageBuilder.PdfPageSpec> specs = new ArrayList<>(pages.size());
        for (int p1 : pages) {
            specs.add(new PdfImageBuilder.PdfPageSpec(singleEntry.file, p1 - 1));
        }
        String ts = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
        File outFile = new File(OcrShareProvider.getSharedDir(this), "QDoc_Split_" + ts + ".pdf");
        runPdfSpecsBuild(specs, 1900, 86, outFile, 0);
    }

    private void startCompressPdf() {
        if (isProcessing || singleEntry == null) return;
        List<PdfImageBuilder.PdfPageSpec> specs = new ArrayList<>(singleEntry.pageCount);
        for (int p = 0; p < singleEntry.pageCount; p++) {
            specs.add(new PdfImageBuilder.PdfPageSpec(singleEntry.file, p));
        }
        int maxSide = (compressPreset == 0) ? 1240 : (compressPreset == 1 ? 1654 : 2100);
        int quality = (compressPreset == 0) ? 65 : (compressPreset == 1 ? 78 : 88);
        String ts = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
        File outFile = new File(OcrShareProvider.getSharedDir(this), "QDoc_Compressed_" + ts + ".pdf");
        runPdfSpecsBuild(specs, maxSide, quality, outFile, singleEntry.byteSize);
    }

    private void runPdfSpecsBuild(List<PdfImageBuilder.PdfPageSpec> specs,
                                  int maxSide,
                                  int quality,
                                  File outFile,
                                  long sourceBytes) {
        isProcessing = true;
        progDone = 0;
        progTotal = specs.size();
        outputPdfFile = null;
        outputSourceBytes = sourceBytes;
        renderUi();

        executor.execute(() -> {
            try {
                PdfImageBuilder.buildPdfFromPdfPages(specs, maxSide, quality, outFile, (done, total) ->
                        mainHandler.post(() -> {
                            progDone = done;
                            progTotal = total;
                            renderUi();
                        }));
                String toolLabel = (activeTab == 0) ? "รวม PDF" : (activeTab == 1 ? "แยกหน้า PDF" : "ย่อขนาด PDF");
                RecentDocsStore.record(this, outFile.getName(), toolLabel, outFile,
                        "application/pdf", String.format(Locale.US, "%d หน้า", specs.size()), "");
                mainHandler.post(() -> {
                    isProcessing = false;
                    outputPdfFile = outFile;
                    outputPageCount = specs.size();
                    renderUi();
                });
            } catch (Exception e) {
                mainHandler.post(() -> {
                    isProcessing = false;
                    Toast.makeText(this, "ประมวลผล PDF ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show();
                    renderUi();
                });
            }
        });
    }

    private static List<Integer> parsePdfPageRange(String expr, int maxPage) {
        Set<Integer> picked = new HashSet<>();
        String clean = (expr != null) ? expr.trim() : "";
        if (clean.isEmpty()) {
            for (int p = 1; p <= maxPage; p++) picked.add(p);
        } else {
            String[] parts = clean.split("[,\\s]+");
            for (String part : parts) {
                if (part.isEmpty()) continue;
                int dash = part.indexOf('-');
                try {
                    if (dash > 0) {
                        int a = Integer.parseInt(part.substring(0, dash).trim());
                        int b = Integer.parseInt(part.substring(dash + 1).trim());
                        int lo = Math.max(1, Math.min(a, b));
                        int hi = Math.min(maxPage, Math.max(a, b));
                        for (int p = lo; p <= hi; p++) picked.add(p);
                    } else {
                        int p = Integer.parseInt(part);
                        if (p >= 1 && p <= maxPage) picked.add(p);
                    }
                } catch (NumberFormatException ignored) {}
            }
        }
        List<Integer> out = new ArrayList<>();
        for (int p = 1; p <= maxPage; p++) {
            if (picked.contains(p)) out.add(p);
        }
        return out;
    }

    private void launchSavePdf() {
        if (outputPdfFile == null || !outputPdfFile.exists()) return;
        Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("application/pdf");
        i.putExtra(Intent.EXTRA_TITLE, outputPdfFile.getName());
        startActivityForResult(i, REQ_SAVE_OUT_PDF);
    }

    private void saveOutputToUri(Uri dstUri) {
        if (outputPdfFile == null || !outputPdfFile.exists()) return;
        final File src = outputPdfFile;
        executor.execute(() -> {
            try (InputStream in = new FileInputStream(src);
                 OutputStream out = getContentResolver().openOutputStream(dstUri)) {
                if (out == null) throw new IllegalStateException("Cannot open destination");
                byte[] buf = new byte[65536];
                int n;
                while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                out.flush();
                mainHandler.post(() -> Toast.makeText(this, "บันทึกไฟล์ PDF สำเร็จ", Toast.LENGTH_SHORT).show());
            } catch (Exception e) {
                mainHandler.post(() -> Toast.makeText(this, "บันทึก PDF ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    private void shareOutputPdf() {
        if (!ProEntitlementManager.requireProForShare(this)) return;
        if (outputPdfFile == null || !outputPdfFile.exists()) return;
        try {
            Uri uri = OcrShareProvider.getUriForFile(outputPdfFile);
            Intent intent = new Intent(Intent.ACTION_SEND);
            intent.setType("application/pdf");
            intent.putExtra(Intent.EXTRA_STREAM, uri);
            intent.putExtra(Intent.EXTRA_SUBJECT, outputPdfFile.getName());
            intent.setClipData(ClipData.newRawUri(outputPdfFile.getName(), uri));
            intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            startActivity(Intent.createChooser(intent, "แชร์ไฟล์ PDF ผ่าน..."));
        } catch (Exception e) {
            Toast.makeText(this, "แชร์ PDF ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show();
        }
    }

    private void sendPdfToOcr() {
        if (outputPdfFile == null || !outputPdfFile.exists()) return;
        Intent res = new Intent();
        res.putExtra(ImageToPdfActivity.EXTRA_OCR_PDF_PATH, outputPdfFile.getAbsolutePath());
        setResult(RESULT_OK, res);
        finish();
    }

    private String queryDisplayName(Uri uri, String fallback) {
        if ("file".equals(uri.getScheme()) && uri.getPath() != null) {
            return new File(uri.getPath()).getName();
        }
        try (Cursor c = getContentResolver().query(uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (c != null && c.moveToFirst()) {
                String n = c.getString(0);
                if (n != null && !n.trim().isEmpty()) return n;
            }
        } catch (Exception ignored) {}
        return fallback;
    }
}
