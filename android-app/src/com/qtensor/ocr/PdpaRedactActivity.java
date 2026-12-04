package com.qtensor.ocr;

import android.app.Activity;
import android.content.ClipData;
import android.content.ContentValues;
import android.content.Context;
import android.content.Intent;
import android.database.Cursor;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Rect;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.graphics.pdf.PdfRenderer;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.os.Handler;
import android.os.Looper;
import android.os.ParcelFileDescriptor;
import android.provider.MediaStore;
import android.provider.OpenableColumns;
import android.text.TextUtils;
import android.util.SparseArray;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.View;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import org.json.JSONArray;
import org.json.JSONObject;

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
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Single-purpose PDPA Document Redaction Tool:
 * - Pick Image or PDF
 * - Auto-detect sensitive info via offline OCR line boxes + OpenThai NLP + Thai regexes
 * - Interactive live preview: toggle individual detected items ON/OFF, switch Mosaic Blur vs Blackout,
 *   and finger-drag to add custom manual redaction rectangles
 * - Export clean redacted JPG or PDF with bottom-anchored Save & Share
 */
public class PdpaRedactActivity extends Activity {

    private static final int REQ_PICK_DOC = 971;
    private static final int REQ_SAVE_PDF = 972;

    private static final int TEXT_PRIMARY = 0xFF0F172A;
    private static final int TEXT_SECONDARY = 0xFF64748B;
    private static final int ACCENT_BLUE = 0xFF2563EB;
    private static final int ACCENT_EMERALD = 0xFF059669;
    private static final int ACCENT_INDIGO = 0xFF4F46E5;
    private static final int ACCENT_RED = 0xFFDC2626;
    private static final int BG_SOFT = 0xFFF1F5F9;

    private static final Pattern PAT_THAI_ID = Pattern.compile("(?<!\\d)\\d[\\s-]?\\d{4}[\\s-]?\\d{5}[\\s-]?\\d{2}[\\s-]?\\d(?!\\d)");
    private static final Pattern PAT_PHONE = Pattern.compile("(?<!\\d)(?:0[689]\\d[\\s-]?\\d{3}[\\s-]?\\d{4}|0[2-7][\\s-]?\\d{3}[\\s-]?\\d{3,4})(?!\\d)");
    private static final Pattern PAT_EMAIL = Pattern.compile("[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}");
    private static final Pattern PAT_BANK = Pattern.compile("(?<!\\d)\\d{3}[\\s-]?\\d[\\s-]?\\d{5}[\\s-]?\\d(?!\\d)");

    private static final class RedactBox {
        final String label;
        final String text;
        final float x1, y1, x2, y2; // normalized 0..1
        boolean enabled;
        final boolean manual;

        RedactBox(String label, String text, float x1, float y1, float x2, float y2, boolean enabled, boolean manual) {
            this.label = label;
            this.text = text;
            this.x1 = Math.max(0f, Math.min(1f, x1));
            this.y1 = Math.max(0f, Math.min(1f, y1));
            this.x2 = Math.max(0f, Math.min(1f, x2));
            this.y2 = Math.max(0f, Math.min(1f, y2));
            this.enabled = enabled;
            this.manual = manual;
        }
    }

    private ModelCatalogManager catalog;
    private long nativeHandle = 0L;
    private volatile boolean modelsReady = false;

    private boolean isPdf = false;
    private File sourceFile = null;
    private String sourceName = "";
    private int totalPages = 0;
    private int currentPageIdx = 0;

    private final SparseArray<List<RedactBox>> pageAutoBoxes = new SparseArray<>();
    private final SparseArray<List<RedactBox>> pageManualBoxes = new SparseArray<>();
    private Bitmap currentPreviewBmp = null;

    private int redactionStyle = 0; // 0 = เบลอ (Mosaic), 1 = คาดดำ
    private boolean isAnalyzing = false;
    private boolean isExporting = false;
    private int progDone = 0;
    private int progTotal = 0;
    private File outputFile = null;

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private final Handler mainHandler = new Handler(Looper.getMainLooper());

    private LinearLayout contentContainer;
    private LinearLayout bottomDock;
    private RedactPreviewView previewViewRef = null;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        catalog = new ModelCatalogManager(this);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackground(LiquidGlass.canvasBackdrop(true));
        root.setFitsSystemWindows(true);

        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.HORIZONTAL);
        topBar.setGravity(Gravity.CENTER_VERTICAL);
        topBar.setPadding(dp(14), dp(12), dp(14), dp(8));

        TextView backBtn = makePillText("← กลับ", BG_SOFT, TEXT_PRIMARY);
        backBtn.setOnClickListener(v -> finish());
        topBar.addView(backBtn);

        TextView titleTv = new TextView(this);
        titleTv.setText("เบลอข้อมูล (PDPA)");
        titleTv.setTextColor(TEXT_PRIMARY);
        titleTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 17f);
        titleTv.setTypeface(Typeface.DEFAULT_BOLD);
        titleTv.setGravity(Gravity.CENTER);
        titleTv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        topBar.addView(titleTv);

        LinearLayout pickTop = LiquidGlass.vectorActionPill(
                this, R.drawable.ic_lg_file, "เลือกไฟล์", 0xFFEFF6FF, ACCENT_BLUE,
                v -> {
                    if (!isAnalyzing && !isExporting) pickDocument();
                });
        pickTop.setPadding(dp(10), dp(6), dp(11), dp(6));
        topBar.addView(pickTop);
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

        executor.execute(() -> {
            try {
                nativeHandle = QTensorOcrNative.nativeCreate(4);
                if (!catalog.isTextInstalled()) catalog.installBundledTextModel();
                File txtModel = catalog.findFile(ModelCatalogManager.FILE_TEXT_QOCR);
                int rcT = QTensorOcrNative.nativeLoadText(nativeHandle, txtModel.getAbsolutePath());
                File nlpModel = catalog.installBundledNlpModel();
                QTensorOcrNative.nativeLoadNlp(nativeHandle, nlpModel.getAbsolutePath());
                QTensorOcrNative.nativeSetQualityMode(nativeHandle, false);
                modelsReady = (rcT == 0);
            } catch (Exception ignored) {}
        });
    }

    @Override
    protected void onDestroy() {
        if (currentPreviewBmp != null && !currentPreviewBmp.isRecycled()) {
            currentPreviewBmp.recycle();
        }
        final long h = nativeHandle;
        nativeHandle = 0L;
        executor.execute(() -> {
            if (h != 0L) QTensorOcrNative.nativeDestroy(h);
        });
        executor.shutdown();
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

    private List<RedactBox> getAutoBoxes(int pageIdx) {
        List<RedactBox> list = pageAutoBoxes.get(pageIdx);
        if (list == null) {
            list = new ArrayList<>();
            pageAutoBoxes.put(pageIdx, list);
        }
        return list;
    }

    private List<RedactBox> getManualBoxes(int pageIdx) {
        List<RedactBox> list = pageManualBoxes.get(pageIdx);
        if (list == null) {
            list = new ArrayList<>();
            pageManualBoxes.put(pageIdx, list);
        }
        return list;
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
        okTitle.setText(isPdf ? "สร้าง PDF ที่เบลอแล้วสำเร็จ" : "สร้างภาพที่เบลอแล้วสำเร็จ");
        okTitle.setTextColor(ACCENT_EMERALD);
        okTitle.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14.5f);
        okTitle.setTypeface(Typeface.DEFAULT_BOLD);
        titleCol.addView(okTitle);

        double kb = outputFile.length() / 1024.0;
        TextView okInfo = new TextView(this);
        okInfo.setText(String.format(Locale.US, "%s · %.0f KB", outputFile.getName(), kb));
        okInfo.setTextColor(TEXT_SECONDARY);
        okInfo.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
        okInfo.setPadding(0, dp(2), 0, 0);
        titleCol.addView(okInfo);
        headerRow.addView(titleCol);

        FrameLayout closeBtn = LiquidGlass.vectorIconSquare(
                this, R.drawable.ic_close, 32, 16, BG_SOFT, TEXT_SECONDARY, true, v -> {
                    outputFile = null;
                    renderUi();
                });
        closeBtn.setLayoutParams(new LinearLayout.LayoutParams(dp(32), dp(32)));
        headerRow.addView(closeBtn);

        LinearLayout.LayoutParams hrLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        hrLp.bottomMargin = dp(12);
        headerRow.setLayoutParams(hrLp);
        doneCard.addView(headerRow);

        if (isPdf) {
            doneCard.addView(LiquidGlass.buildResultActionRow(
                    this,
                    v -> launchSavePdf(),
                    v -> shareOutputFile("application/pdf"),
                    null,
                    0,
                    null));
        } else {
            LinearLayout actRow = new LinearLayout(this);
            actRow.setOrientation(LinearLayout.HORIZONTAL);

            LinearLayout galBtn = LiquidGlass.vectorActionPill(
                    this, R.drawable.ic_save, "ลงคลังภาพ", ACCENT_EMERALD, Color.WHITE, v -> saveImageToGallery());
            galBtn.setLayoutParams(new LinearLayout.LayoutParams(0, dp(42), 1f));
            actRow.addView(galBtn);

            View g = new View(this);
            g.setLayoutParams(new LinearLayout.LayoutParams(dp(8), 1));
            actRow.addView(g);

            LinearLayout shareBtn = LiquidGlass.vectorActionPill(
                    this, R.drawable.ic_share, "แชร์รูป", ACCENT_INDIGO, Color.WHITE, v -> shareOutputFile("image/jpeg"));
            shareBtn.setLayoutParams(new LinearLayout.LayoutParams(0, dp(42), 1f));
            actRow.addView(shareBtn);
            doneCard.addView(actRow);
        }
        return doneCard;
    }

    private void renderUi() {
        previewViewRef = null;
        contentContainer.removeAllViews();
        bottomDock.removeAllViews();

        if (sourceFile == null) {
            LinearLayout empty = makeCardBox();
            empty.setGravity(Gravity.CENTER_HORIZONTAL);
            empty.setPadding(dp(18), dp(26), dp(18), dp(22));

            FrameLayout well = LiquidGlass.iconWell(this, R.drawable.ic_lg_redact, 48, 24, ACCENT_RED, true);
            LinearLayout.LayoutParams wLp = new LinearLayout.LayoutParams(dp(48), dp(48));
            wLp.bottomMargin = dp(12);
            well.setLayoutParams(wLp);
            empty.addView(well);

            TextView t = new TextView(this);
            t.setText("เบลอ / คาดดำข้อมูลส่วนตัว (PDPA)");
            t.setTextColor(TEXT_PRIMARY);
            t.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 16f);
            t.setTypeface(Typeface.DEFAULT_BOLD);
            t.setGravity(Gravity.CENTER);
            empty.addView(t);

            TextView s = new TextView(this);
            s.setText("นำเข้ารูปภาพหรือ PDF ให้ AI ค้นหาเลขบัตร เบอร์โทร ชื่อ-สกุล และเลขบัญชีอัตโนมัติ แล้วเลือกเบลอทีละจุดหรือลากปาดเพิ่มเองได้ก่อนบันทึก");
            s.setTextColor(TEXT_SECONDARY);
            s.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
            s.setGravity(Gravity.CENTER);
            s.setPadding(0, dp(6), 0, dp(18));
            empty.addView(s);

            LinearLayout pickBtn = LiquidGlass.vectorActionPill(
                    this, R.drawable.ic_lg_file, "เลือกรูปภาพ หรือ ไฟล์ PDF", ACCENT_BLUE, Color.WHITE,
                    v -> pickDocument());
            pickBtn.setLayoutParams(new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(46)));
            empty.addView(pickBtn);

            contentContainer.addView(empty);
            bottomDock.setVisibility(View.GONE);
            return;
        }

        // 1) Interactive Preview Card
        LinearLayout pvCard = makeCardBox();
        LinearLayout.LayoutParams pvLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        pvLp.bottomMargin = dp(10);
        pvCard.setLayoutParams(pvLp);

        if (isPdf && totalPages > 1) {
            LinearLayout navRow = new LinearLayout(this);
            navRow.setOrientation(LinearLayout.HORIZONTAL);
            navRow.setGravity(Gravity.CENTER_VERTICAL);
            LinearLayout.LayoutParams nrLp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            nrLp.bottomMargin = dp(8);
            navRow.setLayoutParams(nrLp);

            TextView prevBtn = makePillText("← ก่อนหน้า", BG_SOFT,
                    currentPageIdx > 0 ? TEXT_PRIMARY : 0xFFCBD5E1);
            prevBtn.setEnabled(currentPageIdx > 0 && !isAnalyzing && !isExporting);
            prevBtn.setOnClickListener(v -> {
                if (currentPageIdx > 0 && !isAnalyzing && !isExporting) {
                    currentPageIdx--;
                    loadAndAnalyzePage(currentPageIdx);
                }
            });
            navRow.addView(prevBtn);

            TextView pageTv = new TextView(this);
            pageTv.setText(String.format(Locale.US, "หน้า %d / %d", currentPageIdx + 1, totalPages));
            pageTv.setTextColor(TEXT_PRIMARY);
            pageTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13f);
            pageTv.setTypeface(Typeface.DEFAULT_BOLD);
            pageTv.setGravity(Gravity.CENTER);
            pageTv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
            navRow.addView(pageTv);

            TextView nextBtn = makePillText("ถัดไป →", BG_SOFT,
                    currentPageIdx + 1 < totalPages ? TEXT_PRIMARY : 0xFFCBD5E1);
            nextBtn.setEnabled(currentPageIdx + 1 < totalPages && !isAnalyzing && !isExporting);
            nextBtn.setOnClickListener(v -> {
                if (currentPageIdx + 1 < totalPages && !isAnalyzing && !isExporting) {
                    currentPageIdx++;
                    loadAndAnalyzePage(currentPageIdx);
                }
            });
            navRow.addView(nextBtn);
            pvCard.addView(navRow);
        }

        RedactPreviewView pv = new RedactPreviewView(this);
        previewViewRef = pv;
        pv.setLayoutParams(new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(330)));
        pvCard.addView(pv);

        LinearLayout pvCtrlRow = new LinearLayout(this);
        pvCtrlRow.setOrientation(LinearLayout.HORIZONTAL);
        pvCtrlRow.setGravity(Gravity.CENTER_VERTICAL);
        pvCtrlRow.setPadding(0, dp(8), 0, 0);

        TextView dragHint = new TextView(this);
        dragHint.setText("ลากนิ้วบนภาพเพื่อเบลอจุดเพิ่มเติมเอง");
        dragHint.setTextColor(TEXT_SECONDARY);
        dragHint.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11.5f);
        dragHint.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        pvCtrlRow.addView(dragHint);

        List<RedactBox> manualList = getManualBoxes(currentPageIdx);
        if (!manualList.isEmpty()) {
            TextView undoBtn = makePillText("ย้อนกลับจุดที่วาด", 0xFFFEF2F2, ACCENT_RED);
            undoBtn.setPadding(dp(10), dp(5), dp(10), dp(5));
            undoBtn.setOnClickListener(v -> {
                if (!manualList.isEmpty()) {
                    manualList.remove(manualList.size() - 1);
                    outputFile = null;
                    renderUi();
                }
            });
            pvCtrlRow.addView(undoBtn);
        }
        pvCard.addView(pvCtrlRow);
        contentContainer.addView(pvCard);

        // 2) Redaction Style Switcher
        LinearLayout styleCard = makeCardBox();
        LinearLayout.LayoutParams scLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        scLp.bottomMargin = dp(10);
        styleCard.setLayoutParams(scLp);

        TextView stLbl = new TextView(this);
        stLbl.setText("รูปแบบการปิดทับ");
        stLbl.setTextColor(TEXT_PRIMARY);
        stLbl.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13.5f);
        stLbl.setTypeface(Typeface.DEFAULT_BOLD);
        stLbl.setPadding(0, 0, 0, dp(8));
        styleCard.addView(stLbl);

        LinearLayout styleTrack = new LinearLayout(this);
        styleTrack.setOrientation(LinearLayout.HORIZONTAL);
        styleTrack.setBackground(LiquidGlass.segmentedTrack(this, 12, true));
        styleTrack.setPadding(dp(4), dp(4), dp(4), dp(4));
        String[] stNames = new String[]{"เบลอ (โมเสก)", "คาดดำทึบ"};
        for (int i = 0; i < stNames.length; i++) {
            final int sIdx = i;
            boolean sel = (redactionStyle == i);
            TextView stv = new TextView(this);
            stv.setText(stNames[i]);
            stv.setGravity(Gravity.CENTER);
            stv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
            stv.setTypeface(sel ? Typeface.DEFAULT_BOLD : Typeface.DEFAULT);
            stv.setTextColor(sel ? TEXT_PRIMARY : TEXT_SECONDARY);
            if (sel) stv.setBackground(LiquidGlass.segmentedThumb(this, 9, true));
            stv.setPadding(dp(8), dp(8), dp(8), dp(8));
            stv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
            stv.setOnClickListener(v -> {
                if (!isExporting && redactionStyle != sIdx) {
                    redactionStyle = sIdx;
                    outputFile = null;
                    renderUi();
                }
            });
            styleTrack.addView(stv);
        }
        styleCard.addView(styleTrack);
        contentContainer.addView(styleCard);

        // 3) Auto-Detected Items List (toggle each individually)
        LinearLayout detCard = makeCardBox();
        LinearLayout detHdr = new LinearLayout(this);
        detHdr.setOrientation(LinearLayout.HORIZONTAL);
        detHdr.setGravity(Gravity.CENTER_VERTICAL);

        List<RedactBox> autoList = getAutoBoxes(currentPageIdx);
        int activeAuto = 0;
        for (RedactBox b : autoList) if (b.enabled) activeAuto++;

        TextView detTitle = new TextView(this);
        detTitle.setText(isAnalyzing
                ? "กำลังวิเคราะห์คำสำคัญ..."
                : String.format(Locale.US, "พบข้อมูลสำคัญ (%d/%d จุด)", activeAuto, autoList.size()));
        detTitle.setTextColor(TEXT_PRIMARY);
        detTitle.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13.5f);
        detTitle.setTypeface(Typeface.DEFAULT_BOLD);
        detTitle.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        detHdr.addView(detTitle);

        if (!isAnalyzing && !autoList.isEmpty()) {
            boolean allOn = (activeAuto == autoList.size());
            TextView toggleAll = makePillText(
                    allOn ? "ปิดทั้งหมด" : "เลือกทั้งหมด",
                    0xFFEFF6FF, ACCENT_BLUE);
            toggleAll.setPadding(dp(10), dp(5), dp(10), dp(5));
            toggleAll.setOnClickListener(v -> {
                boolean nextState = !allOn;
                for (RedactBox b : autoList) b.enabled = nextState;
                outputFile = null;
                renderUi();
            });
            detHdr.addView(toggleAll);
        }
        detCard.addView(detHdr);

        if (isAnalyzing) {
            ProgressBar pb = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
            pb.setIndeterminate(true);
            LinearLayout.LayoutParams pbLp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(8));
            pbLp.topMargin = dp(10);
            pb.setLayoutParams(pbLp);
            detCard.addView(pb);
        } else if (autoList.isEmpty()) {
            TextView noneTv = new TextView(this);
            noneTv.setText("ไม่พบข้อมูลส่วนบุคคลอัตโนมัติในหน้านี้ คุณสามารถใช้นิ้วลากทับบนภาพด้านบนเพื่อเบลอเองได้");
            noneTv.setTextColor(TEXT_SECONDARY);
            noneTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
            noneTv.setPadding(0, dp(8), 0, 0);
            detCard.addView(noneTv);
        } else {
            for (RedactBox item : autoList) {
                LinearLayout row = new LinearLayout(this);
                row.setOrientation(LinearLayout.HORIZONTAL);
                row.setGravity(Gravity.CENTER_VERTICAL);
                row.setBackground(LiquidGlass.solidPill(this, 11, item.enabled ? 0xFFFEF2F2 : BG_SOFT));
                row.setPadding(dp(10), dp(8), dp(10), dp(8));
                LinearLayout.LayoutParams rlp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                rlp.topMargin = dp(8);
                row.setLayoutParams(rlp);

                TextView catBadge = makePillText(item.label,
                        item.enabled ? 0xFFFEE2E2 : Color.WHITE,
                        item.enabled ? ACCENT_RED : TEXT_SECONDARY);
                catBadge.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11f);
                catBadge.setPadding(dp(8), dp(4), dp(8), dp(4));
                LinearLayout.LayoutParams blp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                blp.rightMargin = dp(8);
                catBadge.setLayoutParams(blp);
                row.addView(catBadge);

                TextView txtTv = new TextView(this);
                txtTv.setText(item.text);
                txtTv.setTextColor(TEXT_PRIMARY);
                txtTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
                txtTv.setSingleLine(true);
                txtTv.setEllipsize(TextUtils.TruncateAt.END);
                txtTv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
                row.addView(txtTv);

                TextView stPill = makePillText(
                        item.enabled ? "ปิดทับ" : "เปิดเผย",
                        item.enabled ? ACCENT_RED : Color.WHITE,
                        item.enabled ? Color.WHITE : TEXT_SECONDARY);
                stPill.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11f);
                stPill.setPadding(dp(9), dp(5), dp(9), dp(5));
                row.addView(stPill);

                row.setOnClickListener(v -> {
                    item.enabled = !item.enabled;
                    outputFile = null;
                    renderUi();
                });
                detCard.addView(row);
            }
        }
        contentContainer.addView(detCard);

        // 4) Bottom Dock
        bottomDock.setVisibility(View.VISIBLE);
        if (isExporting) {
            ProgressBar pb = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
            pb.setMax(Math.max(1, progTotal));
            pb.setProgress(progDone);
            LinearLayout.LayoutParams pbLp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(8));
            pbLp.bottomMargin = dp(6);
            pb.setLayoutParams(pbLp);
            bottomDock.addView(pb);

            TextView progTv = new TextView(this);
            progTv.setText(String.format(Locale.US, "กำลังบันทึกผลลัพธ์ %d / %d...", progDone, progTotal));
            progTv.setTextColor(TEXT_SECONDARY);
            progTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
            progTv.setGravity(Gravity.CENTER);
            bottomDock.addView(progTv);
        } else {
            if (outputFile != null && outputFile.exists()) {
                LinearLayout doneCard = buildDoneCard();
                LinearLayout.LayoutParams dcLp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                dcLp.bottomMargin = dp(8);
                doneCard.setLayoutParams(dcLp);
                bottomDock.addView(doneCard);
            }

            LinearLayout exportBtn = LiquidGlass.vectorActionPill(
                    this, R.drawable.ic_lg_redact,
                    isPdf ? String.format(Locale.US, "สร้าง PDF ที่เบลอแล้ว (%d หน้า)", totalPages)
                            : "สร้างรูปภาพที่เบลอแล้ว",
                    ACCENT_EMERALD, Color.WHITE, v -> startExportRedacted());
            exportBtn.setLayoutParams(new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(46)));
            bottomDock.addView(exportBtn);
        }
    }

    private void drawRedactionsOntoCanvas(Canvas canvas, Bitmap baseBmp, int w, int h, int pageIdx) {
        List<RedactBox> combined = new ArrayList<>();
        combined.addAll(getAutoBoxes(pageIdx));
        combined.addAll(getManualBoxes(pageIdx));

        Paint solidPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        solidPaint.setColor(0xFF0F172A);
        Paint blurBmpPaint = new Paint();
        blurBmpPaint.setFilterBitmap(false);

        int bw = baseBmp.getWidth();
        int bh = baseBmp.getHeight();
        for (RedactBox rb : combined) {
            if (!rb.enabled) continue;
            float rx1 = Math.max(0f, rb.x1 * w);
            float ry1 = Math.max(0f, rb.y1 * h);
            float rx2 = Math.min(w, rb.x2 * w);
            float ry2 = Math.min(h, rb.y2 * h);
            if (rx2 - rx1 < 2f || ry2 - ry1 < 2f) continue;

            if (redactionStyle == 1) {
                canvas.drawRoundRect(new RectF(rx1, ry1, rx2, ry2), 4f, 4f, solidPaint);
            } else {
                int sx1 = Math.max(0, Math.min(bw - 1, Math.round(rb.x1 * bw)));
                int sy1 = Math.max(0, Math.min(bh - 1, Math.round(rb.y1 * bh)));
                int sx2 = Math.max(sx1 + 1, Math.min(bw, Math.round(rb.x2 * bw)));
                int sy2 = Math.max(sy1 + 1, Math.min(bh, Math.round(rb.y2 * bh)));
                try {
                    Bitmap patch = Bitmap.createBitmap(baseBmp, sx1, sy1, sx2 - sx1, sy2 - sy1);
                    int pw = Math.max(2, Math.min(18, (sx2 - sx1) / 14));
                    int ph = Math.max(2, Math.min(10, (sy2 - sy1) / 10));
                    Bitmap tiny = Bitmap.createScaledBitmap(patch, pw, ph, true);
                    canvas.drawBitmap(tiny, new Rect(0, 0, pw, ph), new RectF(rx1, ry1, rx2, ry2), blurBmpPaint);
                    tiny.recycle();
                    patch.recycle();
                } catch (Exception e) {
                    canvas.drawRect(new RectF(rx1, ry1, rx2, ry2), solidPaint);
                }
            }
        }
    }

    private final class RedactPreviewView extends View {
        private final Paint borderPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint draftPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final RectF docRect = new RectF();
        private boolean dragging = false;
        private float startX, startY, curX, curY;

        RedactPreviewView(Context ctx) {
            super(ctx);
            borderPaint.setColor(0xFFCBD5E1);
            borderPaint.setStyle(Paint.Style.STROKE);
            borderPaint.setStrokeWidth(dp(1));

            draftPaint.setColor(0x66EF4444);
            draftPaint.setStyle(Paint.Style.FILL);
        }

        @Override
        protected void onDraw(Canvas canvas) {
            super.onDraw(canvas);
            if (currentPreviewBmp == null || currentPreviewBmp.isRecycled()) return;
            float vw = getWidth();
            float vh = getHeight();
            float bw = currentPreviewBmp.getWidth();
            float bh = currentPreviewBmp.getHeight();
            float scale = Math.min(vw / bw, vh / bh);
            float dw = bw * scale;
            float dh = bh * scale;
            float left = (vw - dw) * 0.5f;
            float top = (vh - dh) * 0.5f;
            docRect.set(left, top, left + dw, top + dh);
            canvas.drawBitmap(currentPreviewBmp, null, docRect, null);

            canvas.save();
            canvas.translate(left, top);
            canvas.clipRect(0f, 0f, dw, dh);
            drawRedactionsOntoCanvas(canvas, currentPreviewBmp, Math.round(dw), Math.round(dh), currentPageIdx);
            if (dragging) {
                float x1 = Math.min(startX, curX) - left;
                float y1 = Math.min(startY, curY) - top;
                float x2 = Math.max(startX, curX) - left;
                float y2 = Math.max(startY, curY) - top;
                canvas.drawRect(x1, y1, x2, y2, draftPaint);
            }
            canvas.restore();

            canvas.drawRect(docRect, borderPaint);
        }

        @Override
        public boolean onTouchEvent(MotionEvent e) {
            if (docRect.width() <= 10f || isAnalyzing || isExporting) return false;
            float x = Math.max(docRect.left, Math.min(docRect.right, e.getX()));
            float y = Math.max(docRect.top, Math.min(docRect.bottom, e.getY()));
            switch (e.getActionMasked()) {
                case MotionEvent.ACTION_DOWN:
                    getParent().requestDisallowInterceptTouchEvent(true);
                    dragging = true;
                    startX = curX = x;
                    startY = curY = y;
                    invalidate();
                    return true;
                case MotionEvent.ACTION_MOVE:
                    curX = x;
                    curY = y;
                    invalidate();
                    return true;
                case MotionEvent.ACTION_UP:
                    curX = x;
                    curY = y;
                    dragging = false;
                    float nx1 = (Math.min(startX, curX) - docRect.left) / docRect.width();
                    float ny1 = (Math.min(startY, curY) - docRect.top) / docRect.height();
                    float nx2 = (Math.max(startX, curX) - docRect.left) / docRect.width();
                    float ny2 = (Math.max(startY, curY) - docRect.top) / docRect.height();
                    if ((nx2 - nx1) > 0.015f && (ny2 - ny1) > 0.01f) {
                        getManualBoxes(currentPageIdx).add(
                                new RedactBox("ปาดเอง", "", nx1, ny1, nx2, ny2, true, true));
                        outputFile = null;
                        renderUi();
                    } else {
                        invalidate();
                    }
                    return true;
            }
            return super.onTouchEvent(e);
        }
    }

    private void pickDocument() {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("*/*");
        i.putExtra(Intent.EXTRA_MIME_TYPES, new String[]{"image/*", "application/pdf"});
        startActivityForResult(i, REQ_PICK_DOC);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK || data == null || data.getData() == null) return;
        if (requestCode == REQ_PICK_DOC) {
            importDocument(data.getData());
        } else if (requestCode == REQ_SAVE_PDF) {
            savePdfToUri(data.getData());
        }
    }

    private void importDocument(Uri uri) {
        outputFile = null;
        pageAutoBoxes.clear();
        pageManualBoxes.clear();
        currentPageIdx = 0;

        String name = queryDisplayName(uri, "document");
        String mime = getContentResolver().getType(uri);
        boolean pickedPdf = (mime != null && mime.toLowerCase(Locale.US).contains("pdf"))
                || name.toLowerCase(Locale.US).endsWith(".pdf");

        executor.execute(() -> {
            try {
                File cache;
                int pages = 1;
                if (pickedPdf) {
                    cache = new File(getCacheDir(), "pdpa_src.pdf");
                    try (InputStream in = getContentResolver().openInputStream(uri);
                         FileOutputStream out = new FileOutputStream(cache)) {
                        if (in == null) throw new IllegalStateException("Cannot open PDF");
                        byte[] buf = new byte[65536];
                        int n;
                        while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                        out.flush();
                    }
                    try (ParcelFileDescriptor pfd = ParcelFileDescriptor.open(cache, ParcelFileDescriptor.MODE_READ_ONLY);
                         PdfRenderer r = new PdfRenderer(pfd)) {
                        pages = r.getPageCount();
                    }
                    if (pages <= 0) throw new IllegalStateException("PDF ไม่มีหน้าเอกสาร");
                } else {
                    Bitmap b = PdfImageBuilder.decodeOrientedBitmap(this, uri, 2200, 0);
                    cache = new File(getCacheDir(), "pdpa_src.jpg");
                    try (FileOutputStream fos = new FileOutputStream(cache)) {
                        b.compress(Bitmap.CompressFormat.JPEG, 95, fos);
                        fos.flush();
                    }
                    b.recycle();
                }

                final int finalPages = pages;
                final File finalFile = cache;
                mainHandler.post(() -> {
                    isPdf = pickedPdf;
                    sourceFile = finalFile;
                    sourceName = name;
                    totalPages = finalPages;
                    currentPageIdx = 0;
                    loadAndAnalyzePage(0);
                });
            } catch (Exception e) {
                mainHandler.post(() -> Toast.makeText(this, "เปิดไฟล์ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    private void loadAndAnalyzePage(final int pageIdx) {
        final File src = sourceFile;
        if (src == null) return;
        final boolean needDetect = (pageAutoBoxes.get(pageIdx) == null);
        isAnalyzing = needDetect;
        renderUi();

        executor.execute(() -> {
            try {
                File pageJpg = new File(getCacheDir(), "pdpa_page_" + pageIdx + ".jpg");
                Bitmap previewBmp;
                if (isPdf) {
                    try (ParcelFileDescriptor pfd = ParcelFileDescriptor.open(src, ParcelFileDescriptor.MODE_READ_ONLY);
                         PdfRenderer r = new PdfRenderer(pfd);
                         PdfRenderer.Page page = r.openPage(pageIdx)) {
                        float pw = Math.max(72f, page.getWidth());
                        float ph = Math.max(72f, page.getHeight());
                        float s = 1800f / Math.max(pw, ph);
                        Bitmap full = Bitmap.createBitmap(
                                Math.max(64, Math.round(pw * s)),
                                Math.max(64, Math.round(ph * s)),
                                Bitmap.Config.ARGB_8888);
                        full.eraseColor(Color.WHITE);
                        page.render(full, null, null, PdfRenderer.Page.RENDER_MODE_FOR_PRINT);
                        try (FileOutputStream fos = new FileOutputStream(pageJpg)) {
                            full.compress(Bitmap.CompressFormat.JPEG, 94, fos);
                            fos.flush();
                        }
                        float ps = Math.min(1f, 960f / Math.max(full.getWidth(), full.getHeight()));
                        previewBmp = Bitmap.createScaledBitmap(full,
                                Math.max(32, Math.round(full.getWidth() * ps)),
                                Math.max(32, Math.round(full.getHeight() * ps)), true);
                        full.recycle();
                    }
                } else {
                    Bitmap full = BitmapFactory.decodeFile(src.getAbsolutePath());
                    if (full == null) throw new IllegalStateException("Cannot decode image");
                    float ps = Math.min(1f, 960f / Math.max(full.getWidth(), full.getHeight()));
                    previewBmp = Bitmap.createScaledBitmap(full,
                            Math.max(32, Math.round(full.getWidth() * ps)),
                            Math.max(32, Math.round(full.getHeight() * ps)), true);
                    full.recycle();
                    pageJpg = src;
                }

                mainHandler.post(() -> {
                    if (currentPreviewBmp != null && !currentPreviewBmp.isRecycled()) currentPreviewBmp.recycle();
                    currentPreviewBmp = previewBmp;
                    renderUi();
                });

                if (needDetect) {
                    while (!modelsReady && nativeHandle == 0L) {
                        Thread.sleep(80);
                    }
                    if (!modelsReady && nativeHandle != 0L) {
                        // wait briefly for model loader
                        for (int w = 0; w < 40 && !modelsReady; w++) Thread.sleep(100);
                    }
                    List<RedactBox> found = new ArrayList<>();
                    if (modelsReady && nativeHandle != 0L) {
                        String jsonStr = QTensorOcrNative.nativeDetectTextBoxesJson(nativeHandle, pageJpg.getAbsolutePath());
                        JSONObject root = new JSONObject(jsonStr);
                        if (root.optBoolean("ok", false)) {
                            found.addAll(extractSensitiveBoxes(root));
                        }
                    }
                    mainHandler.post(() -> {
                        pageAutoBoxes.put(pageIdx, found);
                        isAnalyzing = false;
                        renderUi();
                    });
                } else {
                    mainHandler.post(() -> {
                        isAnalyzing = false;
                        renderUi();
                    });
                }
            } catch (Exception e) {
                mainHandler.post(() -> {
                    isAnalyzing = false;
                    Toast.makeText(this, "วิเคราะห์ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_SHORT).show();
                    renderUi();
                });
            }
        });
    }

    private static List<RedactBox> extractSensitiveBoxes(JSONObject root) {
        List<RedactBox> out = new ArrayList<>();
        JSONArray boxes = root.optJSONArray("boxes");
        JSONArray entities = root.optJSONArray("entities");
        if (boxes == null) return out;

        List<String[]> nlpList = new ArrayList<>();
        if (entities != null) {
            for (int i = 0; i < entities.length(); i++) {
                JSONObject e = entities.optJSONObject(i);
                if (e == null) continue;
                String lbl = e.optString("label", "").trim();
                String txt = e.optString("text", "").trim();
                if (txt.length() >= 2) {
                    nlpList.add(new String[]{friendlyNlpLabel(lbl), txt});
                }
            }
        }

        Set<String> seenKeys = new HashSet<>();
        for (int i = 0; i < boxes.length(); i++) {
            JSONObject b = boxes.optJSONObject(i);
            if (b == null) continue;
            float x1 = (float) b.optDouble("x1", 0);
            float y1 = (float) b.optDouble("y1", 0);
            float x2 = (float) b.optDouble("x2", 0);
            float y2 = (float) b.optDouble("y2", 0);
            String line = b.optString("text", "");
            if (line.trim().isEmpty()) continue;

            // 1) Regex patterns (high precision)
            addRegexMatches("เลขบัตร", PAT_THAI_ID, line, x1, y1, x2, y2, i, seenKeys, out);
            addRegexMatches("เบอร์โทร", PAT_PHONE, line, x1, y1, x2, y2, i, seenKeys, out);
            addRegexMatches("อีเมล", PAT_EMAIL, line, x1, y1, x2, y2, i, seenKeys, out);
            addRegexMatches("เลขบัญชี", PAT_BANK, line, x1, y1, x2, y2, i, seenKeys, out);

            // 2) OpenThai NLP entity matches
            for (String[] pair : nlpList) {
                String lbl = pair[0];
                String needle = pair[1];
                int idx = line.indexOf(needle);
                if (idx >= 0) {
                    addSliceMatch(lbl, needle, line.length(), idx, idx + needle.length(),
                            x1, y1, x2, y2, i, seenKeys, out);
                }
            }
        }
        return out;
    }

    private static void addRegexMatches(String label, Pattern pat, String line,
                                        float x1, float y1, float x2, float y2, int lineIdx,
                                        Set<String> seenKeys, List<RedactBox> out) {
        Matcher m = pat.matcher(line);
        while (m.find()) {
            addSliceMatch(label, m.group().trim(), line.length(), m.start(), m.end(),
                    x1, y1, x2, y2, lineIdx, seenKeys, out);
        }
    }

    private static void addSliceMatch(String label, String text, int lineLen, int start, int end,
                                      float x1, float y1, float x2, float y2, int lineIdx,
                                      Set<String> seenKeys, List<RedactBox> out) {
        if (lineLen <= 0 || start < 0 || end <= start || text.isEmpty()) return;
        String key = lineIdx + ":" + start + ":" + end;
        if (seenKeys.contains(key)) return;
        seenKeys.add(key);

        float bw = Math.max(0.01f, x2 - x1);
        float sx1 = Math.max(x1 - 0.004f, x1 + bw * ((float) start / lineLen) - 0.005f);
        float sx2 = Math.min(x2 + 0.004f, x1 + bw * ((float) end / lineLen) + 0.005f);
        out.add(new RedactBox(label, text, sx1, y1 - 0.003f, sx2, y2 + 0.003f, true, false));
    }

    private static String friendlyNlpLabel(String raw) {
        String u = raw.toUpperCase(Locale.US);
        if (u.contains("PER") || u.contains("NAME")) return "ชื่อ-สกุล";
        if (u.contains("PHONE") || u.contains("TEL")) return "เบอร์โทร";
        if (u.contains("ID") || u.contains("NAT")) return "เลขบัตร";
        if (u.contains("EMAIL") || u.contains("MAIL")) return "อีเมล";
        if (u.contains("LOC") || u.contains("ADDR")) return "ที่อยู่";
        if (u.contains("ORG")) return "องค์กร";
        return "ข้อมูลสำคัญ";
    }

    private void startExportRedacted() {
        if (isAnalyzing || isExporting || sourceFile == null) return;
        boolean hasEnabledAutoBox = false;
        for (int i = 0; i < pageAutoBoxes.size(); i++) {
            List<RedactBox> boxes = pageAutoBoxes.valueAt(i);
            if (boxes == null) continue;
            for (RedactBox b : boxes) {
                if (b.enabled) {
                    hasEnabledAutoBox = true;
                    break;
                }
            }
            if (hasEnabledAutoBox) break;
        }
        if (hasEnabledAutoBox && !ProEntitlementManager.isPro(this)) {
            ProEntitlementManager.showProUpgradeBottomSheet(
                    this,
                    "ส่งออกไฟล์ที่เบลออัตโนมัติด้วย AI (PDPA) สำหรับผู้ใช้ Pro (โหมดทดลองใช้ดูพรีวิวและปาดเบลอเองได้)",
                    null);
            return;
        }
        isExporting = true;
        progDone = 0;
        progTotal = totalPages;
        outputFile = null;
        renderUi();

        String ts = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
        File dir = OcrShareProvider.getSharedDir(this);

        executor.execute(() -> {
            try {
                if (isPdf) {
                    File outPdf = new File(dir, "QDoc_Redacted_" + ts + ".pdf");
                    final Bitmap[] scratch = new Bitmap[]{null};
                    try (ParcelFileDescriptor pfd = ParcelFileDescriptor.open(sourceFile, ParcelFileDescriptor.MODE_READ_ONLY);
                         PdfRenderer r = new PdfRenderer(pfd)) {
                        PdfImageBuilder.streamRenderedBitmapsAsPdf(totalPages, 88, outPdf,
                                (done, tot) -> mainHandler.post(() -> {
                                    progDone = done;
                                    progTotal = tot;
                                    renderUi();
                                }),
                                idx -> {
                                    if (scratch[0] != null && !scratch[0].isRecycled()) {
                                        scratch[0].recycle();
                                        scratch[0] = null;
                                    }
                                    try (PdfRenderer.Page page = r.openPage(idx)) {
                                        float pw = Math.max(72f, page.getWidth());
                                        float ph = Math.max(72f, page.getHeight());
                                        float s = 1800f / Math.max(pw, ph);
                                        int rw = Math.max(64, Math.round(pw * s));
                                        int rh = Math.max(64, Math.round(ph * s));
                                        Bitmap bmp = Bitmap.createBitmap(rw, rh, Bitmap.Config.ARGB_8888);
                                        bmp.eraseColor(Color.WHITE);
                                        page.render(bmp, null, null, PdfRenderer.Page.RENDER_MODE_FOR_PRINT);
                                        Canvas c = new Canvas(bmp);
                                        drawRedactionsOntoCanvas(c, bmp, rw, rh, idx);
                                        scratch[0] = bmp;
                                        return bmp;
                                    }
                                });
                    }
                    if (scratch[0] != null && !scratch[0].isRecycled()) scratch[0].recycle();
                    RecentDocsStore.record(this, outPdf.getName(), "เบลอข้อมูล PDPA", outPdf,
                            "application/pdf", totalPages + " หน้า · " + sourceName, "");
                    mainHandler.post(() -> {
                        isExporting = false;
                        outputFile = outPdf;
                        renderUi();
                    });
                } else {
                    File outJpg = new File(dir, "QDoc_Redacted_" + ts + ".jpg");
                    Bitmap full = BitmapFactory.decodeFile(sourceFile.getAbsolutePath());
                    if (full == null) throw new IllegalStateException("Cannot decode source image");
                    Bitmap mutable = full.copy(Bitmap.Config.ARGB_8888, true);
                    Canvas c = new Canvas(mutable);
                    drawRedactionsOntoCanvas(c, full, mutable.getWidth(), mutable.getHeight(), 0);
                    full.recycle();
                    try (FileOutputStream fos = new FileOutputStream(outJpg)) {
                        mutable.compress(Bitmap.CompressFormat.JPEG, 94, fos);
                        fos.flush();
                    }
                    mutable.recycle();
                    RecentDocsStore.record(this, outJpg.getName(), "เบลอข้อมูล PDPA", outJpg,
                            "image/jpeg", sourceName, "");
                    mainHandler.post(() -> {
                        isExporting = false;
                        outputFile = outJpg;
                        renderUi();
                    });
                }
            } catch (Exception e) {
                mainHandler.post(() -> {
                    isExporting = false;
                    Toast.makeText(this, "ส่งออกไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show();
                    renderUi();
                });
            }
        });
    }

    private void saveImageToGallery() {
        if (outputFile == null || !outputFile.exists()) return;
        final File src = outputFile;
        executor.execute(() -> {
            try {
                ContentValues cv = new ContentValues();
                cv.put(MediaStore.Images.Media.DISPLAY_NAME, src.getName());
                cv.put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg");
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    cv.put(MediaStore.Images.Media.RELATIVE_PATH,
                            Environment.DIRECTORY_PICTURES + "/QDoc");
                }
                Uri itemUri = getContentResolver().insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv);
                if (itemUri == null) throw new IllegalStateException("MediaStore failed");
                try (FileInputStream in = new FileInputStream(src);
                     OutputStream out = getContentResolver().openOutputStream(itemUri)) {
                    if (out == null) throw new IllegalStateException("Cannot open gallery stream");
                    byte[] buf = new byte[65536];
                    int n;
                    while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                    out.flush();
                }
                mainHandler.post(() -> Toast.makeText(this, "บันทึกรูปลงคลังภาพแล้ว", Toast.LENGTH_SHORT).show());
            } catch (Exception e) {
                mainHandler.post(() -> Toast.makeText(this, "บันทึกไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    private void launchSavePdf() {
        if (outputFile == null || !outputFile.exists()) return;
        Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("application/pdf");
        i.putExtra(Intent.EXTRA_TITLE, outputFile.getName());
        startActivityForResult(i, REQ_SAVE_PDF);
    }

    private void savePdfToUri(Uri dstUri) {
        if (outputFile == null || !outputFile.exists()) return;
        final File src = outputFile;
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
                mainHandler.post(() -> Toast.makeText(this, "บันทึกไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    private void shareOutputFile(String mime) {
        if (!ProEntitlementManager.requireProForShare(this)) return;
        if (outputFile == null || !outputFile.exists()) return;
        try {
            Uri uri = OcrShareProvider.getUriForFile(outputFile);
            Intent intent = new Intent(Intent.ACTION_SEND);
            intent.setType(mime);
            intent.putExtra(Intent.EXTRA_STREAM, uri);
            intent.putExtra(Intent.EXTRA_SUBJECT, outputFile.getName());
            intent.setClipData(ClipData.newRawUri(outputFile.getName(), uri));
            intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            startActivity(Intent.createChooser(intent, "แชร์เอกสารที่เบลอแล้วผ่าน..."));
        } catch (Exception e) {
            Toast.makeText(this, "แชร์ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show();
        }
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
