package com.qtensor.ocr;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.Context;
import android.content.Intent;
import android.database.Cursor;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.graphics.pdf.PdfRenderer;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.ParcelFileDescriptor;
import android.provider.OpenableColumns;
import android.text.Editable;
import android.text.TextWatcher;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.View;
import android.view.Window;
import android.view.WindowManager;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Single-purpose PDF Sign & Watermark / Copy Certification activity.
 * Finger-draw reusable signature, drag placement on PDF page, and add Thai certification text & cross lines.
 */
public class PdfSignWatermarkActivity extends Activity {

    private static final int REQ_PICK_PDF = 501;
    private static final int REQ_SAVE_PDF = 502;
    private static final String SIG_FILE_NAME = "saved_signature.png";

    private static final int TEXT_PRIMARY = 0xFF0F172A;
    private static final int TEXT_SECONDARY = 0xFF64748B;
    private static final int ACCENT_BLUE = 0xFF2563EB;
    private static final int ACCENT_EMERALD = 0xFF059669;
    private static final int ACCENT_INDIGO = 0xFF4F46E5;
    private static final int ACCENT_RED = 0xFFDC2626;
    private static final int BG_SOFT = 0xFFF1F5F9;

    private File sourcePdfFile = null;
    private String sourcePdfName = "";
    private int sourcePageCount = 0;
    private int currentPageIndex = 0;
    private Bitmap pagePreviewBmp = null;

    private Bitmap signatureBmp = null;
    private boolean useSignature = true;
    private boolean includeDate = true;
    private String dateText = PersonalVaultStore.todayThaiDate();
    private float sigNormX = 0.72f;
    private float sigNormY = 0.80f;
    private float sigWidthFrac = 0.26f; // 0.10 .. 0.55 resize slider

    private boolean useWatermark = true;
    private boolean crossLines = true;
    private boolean applyAllPages = false;
    private String watermarkText = "สำเนาถูกต้อง";

    private boolean isProcessing = false;
    private int progDone = 0;
    private int progTotal = 0;
    private File outputPdfFile = null;

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private final Handler mainHandler = new Handler(Looper.getMainLooper());

    private LinearLayout contentContainer;
    private LinearLayout bottomDock;
    private PreviewCanvasView previewViewRef = null;
    private EditText wmEditRef = null;
    private EditText dateEditRef = null;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        loadSavedSignature();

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
        titleTv.setText("เซ็น & ลายน้ำ");
        titleTv.setTextColor(TEXT_PRIMARY);
        titleTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 17f);
        titleTv.setTypeface(Typeface.DEFAULT_BOLD);
        titleTv.setGravity(Gravity.CENTER);
        titleTv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        topBar.addView(titleTv);

        LinearLayout changeBtn = LiquidGlass.vectorActionPill(
                this, R.drawable.ic_lg_file, "เลือก PDF", 0xFFEFF6FF, ACCENT_BLUE,
                v -> {
                    if (!isProcessing) pickPdf();
                });
        changeBtn.setPadding(dp(10), dp(6), dp(11), dp(6));
        topBar.addView(changeBtn);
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
        if (pagePreviewBmp != null && !pagePreviewBmp.isRecycled()) pagePreviewBmp.recycle();
        if (signatureBmp != null && !signatureBmp.isRecycled()) signatureBmp.recycle();
        executor.shutdownNow();
        super.onDestroy();
    }

    private int dp(int v) {
        return LiquidGlass.dp(this, v);
    }

    private void loadSavedSignature() {
        signatureBmp = PersonalVaultStore.getDefaultSignatureBitmap(this);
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

    private FrameLayout makeVectorSquare(int iconRes, int bgCol, int iconTint,
                                         boolean enabled, View.OnClickListener onClick) {
        FrameLayout btn = LiquidGlass.vectorIconSquare(this, iconRes, 32, 16, bgCol, iconTint, enabled, onClick);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(dp(32), dp(32));
        lp.leftMargin = dp(4);
        btn.setLayoutParams(lp);
        return btn;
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
        okTitle.setText("เซ็นเอกสาร & ใส่ลายน้ำสำเร็จ");
        okTitle.setTextColor(ACCENT_EMERALD);
        okTitle.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14.5f);
        okTitle.setTypeface(Typeface.DEFAULT_BOLD);
        titleCol.addView(okTitle);

        double mb = outputPdfFile.length() / (1024.0 * 1024.0);
        TextView okInfo = new TextView(this);
        okInfo.setText(String.format(Locale.US, "%s · %d หน้า · %.2f MB",
                outputPdfFile.getName(), sourcePageCount, mb));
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
        if (wmEditRef != null) {
            watermarkText = wmEditRef.getText().toString();
        }
        if (dateEditRef != null) {
            dateText = dateEditRef.getText().toString();
        }
        wmEditRef = null;
        dateEditRef = null;
        previewViewRef = null;
        contentContainer.removeAllViews();
        bottomDock.removeAllViews();

        if (sourcePdfFile == null) {
            LinearLayout empty = makeCardBox();
            empty.setGravity(Gravity.CENTER_HORIZONTAL);
            empty.setPadding(dp(18), dp(26), dp(18), dp(22));

            FrameLayout well = LiquidGlass.iconWell(this, R.drawable.ic_lg_sign, 48, 24, ACCENT_INDIGO, true);
            LinearLayout.LayoutParams wLp = new LinearLayout.LayoutParams(dp(48), dp(48));
            wLp.bottomMargin = dp(12);
            well.setLayoutParams(wLp);
            empty.addView(well);

            TextView t = new TextView(this);
            t.setText("เซ็นชื่อ & รับรองสำเนา PDF");
            t.setTextColor(TEXT_PRIMARY);
            t.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 16f);
            t.setTypeface(Typeface.DEFAULT_BOLD);
            t.setGravity(Gravity.CENTER);
            empty.addView(t);

            TextView s = new TextView(this);
            s.setText("วาดลายเซ็นด้วยนิ้ว แตะวางตำแหน่งบนหน้าเอกสาร ใส่ข้อความรับรองสำเนาถูกต้องและเส้นขีดคร่อม แบบออฟไลน์ 100%");
            s.setTextColor(TEXT_SECONDARY);
            s.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
            s.setGravity(Gravity.CENTER);
            s.setPadding(0, dp(6), 0, dp(18));
            empty.addView(s);

            LinearLayout pickBtn = LiquidGlass.vectorActionPill(
                    this, R.drawable.ic_lg_file, "เลือกไฟล์ PDF", ACCENT_BLUE, Color.WHITE,
                    v -> pickPdf());
            pickBtn.setLayoutParams(new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(46)));
            empty.addView(pickBtn);

            contentContainer.addView(empty);
            bottomDock.setVisibility(View.GONE);
            return;
        }

        // 1) Interactive Preview + Page Switcher
        LinearLayout pvCard = makeCardBox();
        LinearLayout.LayoutParams pvLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        pvLp.bottomMargin = dp(10);
        pvCard.setLayoutParams(pvLp);

        LinearLayout navRow = new LinearLayout(this);
        navRow.setOrientation(LinearLayout.HORIZONTAL);
        navRow.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams nrLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        nrLp.bottomMargin = dp(8);
        navRow.setLayoutParams(nrLp);

        TextView prevBtn = makePillText("← ก่อนหน้า", BG_SOFT,
                currentPageIndex > 0 ? TEXT_PRIMARY : 0xFFCBD5E1);
        prevBtn.setEnabled(currentPageIndex > 0 && !isProcessing);
        prevBtn.setOnClickListener(v -> {
            if (currentPageIndex > 0 && !isProcessing) {
                currentPageIndex--;
                loadPagePreviewAsync();
            }
        });
        navRow.addView(prevBtn);

        TextView pageTv = new TextView(this);
        pageTv.setText(String.format(Locale.US, "หน้า %d / %d", currentPageIndex + 1, sourcePageCount));
        pageTv.setTextColor(TEXT_PRIMARY);
        pageTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13f);
        pageTv.setTypeface(Typeface.DEFAULT_BOLD);
        pageTv.setGravity(Gravity.CENTER);
        pageTv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        navRow.addView(pageTv);

        TextView nextBtn = makePillText("ถัดไป →", BG_SOFT,
                currentPageIndex + 1 < sourcePageCount ? TEXT_PRIMARY : 0xFFCBD5E1);
        nextBtn.setEnabled(currentPageIndex + 1 < sourcePageCount && !isProcessing);
        nextBtn.setOnClickListener(v -> {
            if (currentPageIndex + 1 < sourcePageCount && !isProcessing) {
                currentPageIndex++;
                loadPagePreviewAsync();
            }
        });
        navRow.addView(nextBtn);
        pvCard.addView(navRow);

        PreviewCanvasView pvView = new PreviewCanvasView(this);
        previewViewRef = pvView;
        LinearLayout.LayoutParams pcLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(310));
        pvView.setLayoutParams(pcLp);
        pvCard.addView(pvView);

        TextView hintTv = new TextView(this);
        hintTv.setText("ลากนิ้วบนหน้าตัวอย่างเพื่อย้ายตำแหน่งลายเซ็น");
        hintTv.setTextColor(TEXT_SECONDARY);
        hintTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11.5f);
        hintTv.setGravity(Gravity.CENTER);
        hintTv.setPadding(0, dp(6), 0, 0);
        pvCard.addView(hintTv);
        contentContainer.addView(pvCard);

        // 2) Signature Card
        LinearLayout sigCard = makeCardBox();
        LinearLayout.LayoutParams scLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        scLp.bottomMargin = dp(10);
        sigCard.setLayoutParams(scLp);

        LinearLayout sigTop = new LinearLayout(this);
        sigTop.setOrientation(LinearLayout.HORIZONTAL);
        sigTop.setGravity(Gravity.CENTER_VERTICAL);

        TextView sigHdr = new TextView(this);
        sigHdr.setText("ลายเซ็น");
        sigHdr.setTextColor(TEXT_PRIMARY);
        sigHdr.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14f);
        sigHdr.setTypeface(Typeface.DEFAULT_BOLD);
        sigHdr.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        sigTop.addView(sigHdr);

        TextView sigToggle = makePillText(
                useSignature ? "เปิดใช้งาน" : "ปิด",
                useSignature ? 0xFFECFDF5 : BG_SOFT,
                useSignature ? ACCENT_EMERALD : TEXT_SECONDARY);
        sigToggle.setOnClickListener(v -> {
            if (isProcessing) return;
            useSignature = !useSignature;
            outputPdfFile = null;
            renderUi();
        });
        sigTop.addView(sigToggle);
        sigCard.addView(sigTop);

        LinearLayout sigBtns = new LinearLayout(this);
        sigBtns.setOrientation(LinearLayout.HORIZONTAL);
        sigBtns.setGravity(Gravity.CENTER_VERTICAL);
        sigBtns.setPadding(0, dp(10), 0, 0);

        LinearLayout drawBtn = LiquidGlass.vectorActionPill(
                this, R.drawable.ic_lg_sign,
                signatureBmp == null ? "วาดลายเซ็น" : "วาดใหม่",
                0xFFEFF6FF, ACCENT_BLUE, v -> showSignaturePadDialog());
        drawBtn.setLayoutParams(new LinearLayout.LayoutParams(0, dp(40), 1f));
        sigBtns.addView(drawBtn);

        java.util.List<PersonalVaultStore.SavedSignature> savedSigs = PersonalVaultStore.loadSignatures(this);
        if (!savedSigs.isEmpty()) {
            View sg = new View(this);
            sg.setLayoutParams(new LinearLayout.LayoutParams(dp(8), 1));
            sigBtns.addView(sg);

            LinearLayout pickSigBtn = LiquidGlass.vectorActionPill(
                    this, R.drawable.ic_lg_history, "เลือกลายเซ็น (" + savedSigs.size() + ")",
                    BG_SOFT, TEXT_PRIMARY, v -> showSignaturePickerDialog());
            pickSigBtn.setLayoutParams(new LinearLayout.LayoutParams(0, dp(40), 1.15f));
            sigBtns.addView(pickSigBtn);
        }
        sigCard.addView(sigBtns);

        LinearLayout sliderRow = new LinearLayout(this);
        sliderRow.setOrientation(LinearLayout.HORIZONTAL);
        sliderRow.setGravity(Gravity.CENTER_VERTICAL);
        sliderRow.setPadding(0, dp(10), 0, 0);

        TextView sizeLbl = new TextView(this);
        sizeLbl.setText(String.format(Locale.US, "ขนาดลายเซ็น %d%%", Math.round(sigWidthFrac * 100f)));
        sizeLbl.setTextColor(TEXT_SECONDARY);
        sizeLbl.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
        sizeLbl.setTypeface(Typeface.DEFAULT_BOLD);
        sliderRow.addView(sizeLbl);

        SeekBar sb = new SeekBar(this);
        sb.setMax(45); // 10% .. 55%
        sb.setProgress(Math.max(0, Math.min(45, Math.round(sigWidthFrac * 100f) - 10)));
        LinearLayout.LayoutParams sbLp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        sbLp.leftMargin = dp(8);
        sb.setLayoutParams(sbLp);
        sb.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar seekBar, int progress, boolean fromUser) {
                sigWidthFrac = (10 + progress) / 100f;
                sizeLbl.setText(String.format(Locale.US, "ขนาดลายเซ็น %d%%", 10 + progress));
                outputPdfFile = null;
                if (previewViewRef != null) previewViewRef.invalidate();
            }
            @Override public void onStartTrackingTouch(SeekBar seekBar) {}
            @Override public void onStopTrackingTouch(SeekBar seekBar) {}
        });
        sliderRow.addView(sb);
        sigCard.addView(sliderRow);

        // Date Attachment row
        LinearLayout dateRow = new LinearLayout(this);
        dateRow.setOrientation(LinearLayout.HORIZONTAL);
        dateRow.setGravity(Gravity.CENTER_VERTICAL);
        dateRow.setPadding(0, dp(10), 0, 0);

        TextView dateToggle = makePillText(
                includeDate ? "แนบวันที่: เปิด" : "แนบวันที่: ปิด",
                includeDate ? 0xFFECFDF5 : BG_SOFT,
                includeDate ? ACCENT_EMERALD : TEXT_SECONDARY);
        dateToggle.setOnClickListener(v -> {
            if (isProcessing) return;
            includeDate = !includeDate;
            outputPdfFile = null;
            renderUi();
        });
        dateRow.addView(dateToggle);

        if (includeDate) {
            EditText dtEt = new EditText(this);
            dtEt.setSingleLine(true);
            dtEt.setText(dateText);
            dtEt.setHint("เช่น " + PersonalVaultStore.todayThaiDate());
            dtEt.setTextColor(TEXT_PRIMARY);
            dtEt.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13f);
            dtEt.setBackground(LiquidGlass.surface(this, 10, true, 0, false));
            dtEt.setPadding(dp(10), dp(7), dp(10), dp(7));
            LinearLayout.LayoutParams dLp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
            dLp.leftMargin = dp(8);
            dtEt.setLayoutParams(dLp);
            dtEt.addTextChangedListener(new TextWatcher() {
                @Override public void beforeTextChanged(CharSequence s, int start, int count, int after) {}
                @Override public void onTextChanged(CharSequence s, int start, int before, int count) {}
                @Override public void afterTextChanged(Editable s) {
                    dateText = s.toString();
                    outputPdfFile = null;
                    if (previewViewRef != null) previewViewRef.invalidate();
                }
            });
            dateEditRef = dtEt;
            dateRow.addView(dtEt);
        }
        sigCard.addView(dateRow);
        contentContainer.addView(sigCard);

        // 3) Watermark & Copy Certification Card
        LinearLayout wmCard = makeCardBox();
        LinearLayout.LayoutParams wcLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        wcLp.bottomMargin = dp(10);
        wmCard.setLayoutParams(wcLp);

        LinearLayout wmTop = new LinearLayout(this);
        wmTop.setOrientation(LinearLayout.HORIZONTAL);
        wmTop.setGravity(Gravity.CENTER_VERTICAL);

        TextView wmHdr = new TextView(this);
        wmHdr.setText("รับรองสำเนา / ลายน้ำ");
        wmHdr.setTextColor(TEXT_PRIMARY);
        wmHdr.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14f);
        wmHdr.setTypeface(Typeface.DEFAULT_BOLD);
        wmHdr.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        wmTop.addView(wmHdr);

        TextView wmToggle = makePillText(
                useWatermark ? "เปิดใช้งาน" : "ปิด",
                useWatermark ? 0xFFECFDF5 : BG_SOFT,
                useWatermark ? ACCENT_EMERALD : TEXT_SECONDARY);
        wmToggle.setOnClickListener(v -> {
            if (isProcessing) return;
            useWatermark = !useWatermark;
            outputPdfFile = null;
            renderUi();
        });
        wmTop.addView(wmToggle);
        wmCard.addView(wmTop);

        if (useWatermark) {
            EditText et = new EditText(this);
            et.setSingleLine(true);
            et.setText(watermarkText);
            et.setHint("ข้อความรับรองสำเนา เช่น สำเนาถูกต้อง");
            et.setTextColor(TEXT_PRIMARY);
            et.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13.5f);
            et.setBackground(LiquidGlass.surface(this, 10, true, 0, false));
            et.setPadding(dp(12), dp(10), dp(12), dp(10));
            LinearLayout.LayoutParams etLp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            etLp.topMargin = dp(10);
            etLp.bottomMargin = dp(8);
            et.setLayoutParams(etLp);
            et.addTextChangedListener(new TextWatcher() {
                @Override public void beforeTextChanged(CharSequence s, int start, int count, int after) {}
                @Override public void onTextChanged(CharSequence s, int start, int before, int count) {}
                @Override public void afterTextChanged(Editable s) {
                    watermarkText = s.toString();
                    outputPdfFile = null;
                    if (previewViewRef != null) previewViewRef.invalidate();
                }
            });
            wmEditRef = et;
            wmCard.addView(et);

            String[] presets = new String[]{
                    "สำเนาถูกต้อง",
                    "ใช้สำหรับสมัครงานเท่านั้น",
                    "ใช้สำหรับติดต่อราชการเท่านั้น",
                    "ใช้สำหรับธุรกรรมธนาคารเท่านั้น"
            };
            LinearLayout chipRow1 = new LinearLayout(this);
            chipRow1.setOrientation(LinearLayout.HORIZONTAL);
            LinearLayout chipRow2 = new LinearLayout(this);
            chipRow2.setOrientation(LinearLayout.HORIZONTAL);
            chipRow2.setPadding(0, dp(6), 0, 0);
            for (int i = 0; i < presets.length; i++) {
                final String pTxt = presets[i];
                TextView chip = makePillText(pTxt, BG_SOFT, ACCENT_BLUE);
                chip.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11.5f);
                chip.setPadding(dp(10), dp(6), dp(10), dp(6));
                LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                        0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
                if (i % 2 == 0) clp.rightMargin = dp(6);
                chip.setLayoutParams(clp);
                chip.setGravity(Gravity.CENTER);
                chip.setOnClickListener(v -> {
                    watermarkText = pTxt;
                    if (wmEditRef != null) wmEditRef.setText(pTxt);
                    if (previewViewRef != null) previewViewRef.invalidate();
                });
                if (i < 2) chipRow1.addView(chip);
                else chipRow2.addView(chip);
            }
            wmCard.addView(chipRow1);
            wmCard.addView(chipRow2);
        }

        LinearLayout optRow = new LinearLayout(this);
        optRow.setOrientation(LinearLayout.HORIZONTAL);
        optRow.setPadding(0, dp(10), 0, 0);

        TextView lineBtn = makePillText(
                crossLines ? "ขีดคร่อมเฉียง: เปิด" : "ขีดคร่อมเฉียง: ปิด",
                crossLines ? 0xFFEFF6FF : BG_SOFT,
                crossLines ? ACCENT_BLUE : TEXT_SECONDARY);
        lineBtn.setGravity(Gravity.CENTER);
        lineBtn.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        lineBtn.setOnClickListener(v -> {
            if (isProcessing) return;
            crossLines = !crossLines;
            outputPdfFile = null;
            renderUi();
        });
        optRow.addView(lineBtn);

        View og = new View(this);
        og.setLayoutParams(new LinearLayout.LayoutParams(dp(8), 1));
        optRow.addView(og);

        TextView scopeBtn = makePillText(
                applyAllPages ? "ใช้กับ: ทุกหน้า" : "ใช้กับ: หน้านี้",
                applyAllPages ? 0xFFEFF6FF : BG_SOFT,
                applyAllPages ? ACCENT_BLUE : TEXT_SECONDARY);
        scopeBtn.setGravity(Gravity.CENTER);
        scopeBtn.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        scopeBtn.setOnClickListener(v -> {
            if (isProcessing) return;
            applyAllPages = !applyAllPages;
            outputPdfFile = null;
            renderUi();
        });
        optRow.addView(scopeBtn);
        wmCard.addView(optRow);

        contentContainer.addView(wmCard);

        // Bottom Dock
        bottomDock.setVisibility(View.VISIBLE);
        if (isProcessing) {
            ProgressBar pb = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
            pb.setMax(Math.max(1, progTotal));
            pb.setProgress(progDone);
            LinearLayout.LayoutParams pbLp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(8));
            pbLp.bottomMargin = dp(6);
            pb.setLayoutParams(pbLp);
            bottomDock.addView(pb);

            TextView progTv = new TextView(this);
            progTv.setText(String.format(Locale.US, "กำลังบันทึกหน้า %d / %d...", progDone, progTotal));
            progTv.setTextColor(TEXT_SECONDARY);
            progTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
            progTv.setGravity(Gravity.CENTER);
            bottomDock.addView(progTv);
        } else {
            if (outputPdfFile != null && outputPdfFile.exists()) {
                LinearLayout doneCard = buildDoneCard();
                LinearLayout.LayoutParams dcLp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                dcLp.bottomMargin = dp(8);
                doneCard.setLayoutParams(dcLp);
                bottomDock.addView(doneCard);
            }

            LinearLayout runBtn = LiquidGlass.vectorActionPill(
                    this, R.drawable.ic_lg_sign, "สร้างไฟล์ PDF ที่เซ็นแล้ว",
                    ACCENT_EMERALD, Color.WHITE, v -> startExportPdf());
            runBtn.setLayoutParams(new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(46)));
            bottomDock.addView(runBtn);
        }
    }

    private void drawAnnotationsOnCanvas(Canvas canvas, int w, int h) {
        if (useWatermark) {
            LiquidGlass.drawDiagonalChannelStamp(
                    canvas,
                    w * 0.5f,
                    h * 0.45f,
                    w * 0.78f,
                    -25f,
                    watermarkText,
                    Math.max(16f, w * 0.032f),
                    crossLines,
                    Color.argb(195, 29, 78, 216));
        }
        if (useSignature) {
            String dateLine = (includeDate && dateText != null && !dateText.trim().isEmpty())
                    ? ("วันที่ " + dateText.trim()) : "";
            Paint dpPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
            dpPaint.setColor(0xFF0F172A);
            float dtPx = Math.max(11f, w * 0.022f);
            dpPaint.setTextSize(dtPx);
            dpPaint.setTextAlign(Paint.Align.CENTER);

            if (signatureBmp != null && !signatureBmp.isRecycled()) {
                float drawW = w * sigWidthFrac;
                float aspect = (float) signatureBmp.getHeight() / Math.max(1f, (float) signatureBmp.getWidth());
                float drawH = drawW * aspect;
                float cx = Math.max(drawW * 0.5f, Math.min(w - drawW * 0.5f, sigNormX * w));
                float cy = Math.max(drawH * 0.5f, Math.min(h - drawH * 0.5f - (dateLine.isEmpty() ? 0f : dtPx * 1.4f), sigNormY * h));
                RectF dst = new RectF(cx - drawW * 0.5f, cy - drawH * 0.5f, cx + drawW * 0.5f, cy + drawH * 0.5f);
                canvas.drawBitmap(signatureBmp, null, dst, new Paint(Paint.FILTER_BITMAP_FLAG));
                if (!dateLine.isEmpty()) {
                    canvas.drawText(dateLine, cx, cy + drawH * 0.5f + dtPx * 1.15f, dpPaint);
                }
            } else if (!dateLine.isEmpty()) {
                float cx = Math.max(w * 0.14f, Math.min(w * 0.86f, sigNormX * w));
                float cy = Math.max(h * 0.10f, Math.min(h * 0.90f, sigNormY * h));
                canvas.drawText(dateLine, cx, cy, dpPaint);
            }
        }
    }

    private final class PreviewCanvasView extends View {
        private final Paint borderPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final RectF pageRect = new RectF();

        PreviewCanvasView(Context ctx) {
            super(ctx);
            borderPaint.setColor(0xFFCBD5E1);
            borderPaint.setStyle(Paint.Style.STROKE);
            borderPaint.setStrokeWidth(dp(1));
        }

        @Override
        protected void onDraw(Canvas canvas) {
            super.onDraw(canvas);
            if (pagePreviewBmp == null || pagePreviewBmp.isRecycled()) return;
            float vw = getWidth();
            float vh = getHeight();
            float bw = pagePreviewBmp.getWidth();
            float bh = pagePreviewBmp.getHeight();
            float scale = Math.min(vw / bw, vh / bh);
            float dw = bw * scale;
            float dh = bh * scale;
            float left = (vw - dw) * 0.5f;
            float top = (vh - dh) * 0.5f;
            pageRect.set(left, top, left + dw, top + dh);
            canvas.drawBitmap(pagePreviewBmp, null, pageRect, null);
            canvas.drawRect(pageRect, borderPaint);

            canvas.save();
            canvas.translate(left, top);
            canvas.clipRect(0, 0, dw, dh);
            drawAnnotationsOnCanvas(canvas, Math.round(dw), Math.round(dh));
            canvas.restore();
        }

        @Override
        public boolean onTouchEvent(MotionEvent event) {
            if (!useSignature || pageRect.width() <= 10f) return false;
            int act = event.getActionMasked();
            if (act == MotionEvent.ACTION_DOWN || act == MotionEvent.ACTION_MOVE) {
                getParent().requestDisallowInterceptTouchEvent(true);
                sigNormX = Math.max(0.08f, Math.min(0.92f, (event.getX() - pageRect.left) / pageRect.width()));
                sigNormY = Math.max(0.08f, Math.min(0.92f, (event.getY() - pageRect.top) / pageRect.height()));
                outputPdfFile = null;
                invalidate();
                return true;
            }
            return super.onTouchEvent(event);
        }
    }

    private static final class SignaturePadView extends View {
        private final Path currentPath = new Path();
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private boolean hasInk = false;

        SignaturePadView(Context ctx) {
            super(ctx);
            paint.setColor(0xFF0F172A);
            paint.setStyle(Paint.Style.STROKE);
            paint.setStrokeCap(Paint.Cap.ROUND);
            paint.setStrokeJoin(Paint.Join.ROUND);
            paint.setStrokeWidth(LiquidGlass.dp(ctx, 4));
        }

        private final java.util.List<Path> paths = new java.util.ArrayList<>();
        private final java.util.List<Integer> colors = new java.util.ArrayList<>();
        private int activeColor = 0xFF0F172A;

        void setInkColor(int color) {
            activeColor = color;
        }

        void clear() {
            paths.clear();
            colors.clear();
            currentPath.reset();
            hasInk = false;
            invalidate();
        }

        boolean isEmpty() {
            return !hasInk;
        }

        Bitmap renderTransparentBitmap() {
            int w = Math.max(300, getWidth());
            int h = Math.max(150, getHeight());
            Bitmap out = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
            Canvas c = new Canvas(out);
            for (int i = 0; i < paths.size(); i++) {
                paint.setColor(colors.get(i));
                c.drawPath(paths.get(i), paint);
            }
            return out;
        }

        @Override
        protected void onDraw(Canvas canvas) {
            super.onDraw(canvas);
            canvas.drawColor(Color.WHITE);
            for (int i = 0; i < paths.size(); i++) {
                paint.setColor(colors.get(i));
                canvas.drawPath(paths.get(i), paint);
            }
            if (!currentPath.isEmpty()) {
                paint.setColor(activeColor);
                canvas.drawPath(currentPath, paint);
            }
        }

        @Override
        public boolean onTouchEvent(MotionEvent e) {
            float x = e.getX();
            float y = e.getY();
            switch (e.getActionMasked()) {
                case MotionEvent.ACTION_DOWN:
                    currentPath.reset();
                    currentPath.moveTo(x, y);
                    hasInk = true;
                    invalidate();
                    return true;
                case MotionEvent.ACTION_MOVE:
                    currentPath.lineTo(x, y);
                    invalidate();
                    return true;
                case MotionEvent.ACTION_UP:
                    currentPath.lineTo(x, y);
                    paths.add(new Path(currentPath));
                    colors.add(activeColor);
                    currentPath.reset();
                    invalidate();
                    return true;
            }
            return super.onTouchEvent(e);
        }
    }

    private void showSignaturePickerDialog() {
        java.util.List<PersonalVaultStore.SavedSignature> list = PersonalVaultStore.loadSignatures(this);
        if (list.isEmpty()) return;

        LinearLayout body = new LinearLayout(this);
        body.setOrientation(LinearLayout.VERTICAL);
        body.setBackground(LiquidGlass.surface(this, 20, true, 0, false));
        body.setPadding(dp(16), dp(16), dp(16), dp(16));

        TextView title = new TextView(this);
        title.setText("เลือกลายเซ็นที่บันทึกไว้");
        title.setTextColor(TEXT_PRIMARY);
        title.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 15.5f);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        title.setPadding(0, 0, 0, dp(10));
        body.addView(title);

        final AlertDialog[] dlgRef = new AlertDialog[1];
        for (PersonalVaultStore.SavedSignature s : list) {
            LinearLayout row = new LinearLayout(this);
            row.setOrientation(LinearLayout.HORIZONTAL);
            row.setGravity(Gravity.CENTER_VERTICAL);
            row.setBackground(LiquidGlass.solidPill(this, 12, BG_SOFT));
            row.setPadding(dp(10), dp(8), dp(10), dp(8));
            LinearLayout.LayoutParams rlp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            rlp.bottomMargin = dp(8);
            row.setLayoutParams(rlp);

            if (!s.imagePath.isEmpty() && new File(s.imagePath).exists()) {
                ImageView iv = new ImageView(this);
                Bitmap sb = BitmapFactory.decodeFile(s.imagePath);
                if (sb != null) iv.setImageBitmap(sb);
                iv.setBackgroundColor(Color.WHITE);
                iv.setScaleType(ImageView.ScaleType.FIT_CENTER);
                LinearLayout.LayoutParams ilp = new LinearLayout.LayoutParams(dp(72), dp(36));
                ilp.rightMargin = dp(10);
                iv.setLayoutParams(ilp);
                row.addView(iv);
            }
            TextView tv = new TextView(this);
            tv.setText(s.name);
            tv.setTextColor(TEXT_PRIMARY);
            tv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13.5f);
            tv.setTypeface(Typeface.DEFAULT_BOLD);
            tv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
            row.addView(tv);

            row.addView(makePillText("ใช้", 0xFFEFF6FF, ACCENT_BLUE));
            row.setOnClickListener(v -> {
                if (!s.imagePath.isEmpty() && new File(s.imagePath).exists()) {
                    Bitmap picked = BitmapFactory.decodeFile(s.imagePath);
                    if (picked != null) {
                        if (signatureBmp != null && !signatureBmp.isRecycled()) signatureBmp.recycle();
                        signatureBmp = picked;
                        useSignature = true;
                        outputPdfFile = null;
                        PersonalVaultStore.setDefaultSignature(this, s.id);
                    }
                }
                if (dlgRef[0] != null) dlgRef[0].dismiss();
                renderUi();
            });
            body.addView(row);
        }

        FrameLayout wrap = new FrameLayout(this);
        wrap.setPadding(dp(12), dp(8), dp(12), dp(14));
        wrap.addView(body);

        AlertDialog dlg = new AlertDialog.Builder(this).setView(wrap).create();
        dlgRef[0] = dlg;
        dlg.show();
        if (dlg.getWindow() != null) {
            Window win = dlg.getWindow();
            win.setBackgroundDrawableResource(android.R.color.transparent);
            win.setGravity(Gravity.BOTTOM);
            win.setLayout(WindowManager.LayoutParams.MATCH_PARENT, WindowManager.LayoutParams.WRAP_CONTENT);
        }
    }

    private void showSignaturePadDialog() {
        LinearLayout body = new LinearLayout(this);
        body.setOrientation(LinearLayout.VERTICAL);
        body.setBackground(LiquidGlass.surface(this, 20, true, 0, false));
        body.setPadding(dp(16), dp(16), dp(16), dp(16));

        TextView title = new TextView(this);
        title.setText("วาดและบันทึกลายเซ็น");
        title.setTextColor(TEXT_PRIMARY);
        title.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 15.5f);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        title.setPadding(0, 0, 0, dp(8));
        body.addView(title);

        EditText nameEt = new EditText(this);
        nameEt.setSingleLine(true);
        nameEt.setText("ลายเซ็น #" + (PersonalVaultStore.loadSignatures(this).size() + 1));
        nameEt.setHint("ชื่อลายเซ็น เช่น ลายเซ็นหลัก");
        nameEt.setTextColor(TEXT_PRIMARY);
        nameEt.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13.5f);
        nameEt.setBackground(LiquidGlass.surface(this, 10, true, 0, false));
        nameEt.setPadding(dp(12), dp(9), dp(12), dp(9));
        LinearLayout.LayoutParams nLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        nLp.bottomMargin = dp(8);
        nameEt.setLayoutParams(nLp);
        body.addView(nameEt);

        FrameLayout padWrap = new FrameLayout(this);
        padWrap.setBackground(LiquidGlass.surface(this, 12, true, ACCENT_BLUE, false));
        padWrap.setPadding(dp(2), dp(2), dp(2), dp(2));
        SignaturePadView pad = new SignaturePadView(this);
        pad.setLayoutParams(new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, dp(180)));
        padWrap.addView(pad);
        body.addView(padWrap);

        LinearLayout colorRow = new LinearLayout(this);
        colorRow.setOrientation(LinearLayout.HORIZONTAL);
        colorRow.setGravity(Gravity.CENTER_VERTICAL);
        colorRow.setPadding(0, dp(10), 0, dp(10));

        TextView blackInk = makePillText("หมึกดำ", 0xFFEFF6FF, ACCENT_BLUE);
        TextView blueInk = makePillText("หมึกน้ำเงิน", BG_SOFT, TEXT_PRIMARY);
        blackInk.setOnClickListener(v -> {
            pad.setInkColor(0xFF0F172A);
            blackInk.setBackground(LiquidGlass.solidPill(this, 12, 0xFFEFF6FF));
            blackInk.setTextColor(ACCENT_BLUE);
            blueInk.setBackground(LiquidGlass.solidPill(this, 12, BG_SOFT));
            blueInk.setTextColor(TEXT_PRIMARY);
        });
        blueInk.setOnClickListener(v -> {
            pad.setInkColor(0xFF1D4ED8);
            blueInk.setBackground(LiquidGlass.solidPill(this, 12, 0xFFEFF6FF));
            blueInk.setTextColor(ACCENT_BLUE);
            blackInk.setBackground(LiquidGlass.solidPill(this, 12, BG_SOFT));
            blackInk.setTextColor(TEXT_PRIMARY);
        });
        colorRow.addView(blackInk);
        View cg = new View(this);
        cg.setLayoutParams(new LinearLayout.LayoutParams(dp(8), 1));
        colorRow.addView(cg);
        colorRow.addView(blueInk);
        body.addView(colorRow);

        final AlertDialog[] dlgRef = new AlertDialog[1];
        LinearLayout actRow = new LinearLayout(this);
        actRow.setOrientation(LinearLayout.HORIZONTAL);

        LinearLayout clearBtn = LiquidGlass.vectorActionPill(
                this, R.drawable.ic_close, "ล้าง", BG_SOFT, TEXT_PRIMARY, v -> pad.clear());
        clearBtn.setLayoutParams(new LinearLayout.LayoutParams(0, dp(42), 1f));
        actRow.addView(clearBtn);

        View ag = new View(this);
        ag.setLayoutParams(new LinearLayout.LayoutParams(dp(8), 1));
        actRow.addView(ag);

        LinearLayout saveBtn = LiquidGlass.vectorActionPill(
                this, R.drawable.ic_lg_check, "บันทึก & ใช้ลายเซ็น", ACCENT_EMERALD, Color.WHITE, v -> {
                    if (pad.isEmpty()) {
                        Toast.makeText(this, "กรุณาวาดลายเซ็นก่อนบันทึก", Toast.LENGTH_SHORT).show();
                        return;
                    }
                    if (!PersonalVaultStore.canSaveMoreSignatures(this)) {
                        if (dlgRef[0] != null) dlgRef[0].dismiss();
                        ProEntitlementManager.showProUpgradeBottomSheet(
                                this,
                                "โหมดทดลองใช้บันทึกลายเซ็นได้สูงสุด 1 ลายเซ็น (ลบอันเดิมหรืออัปเกรด Pro เพื่อบันทึกไม่จำกัด)",
                                this::renderUi);
                        return;
                    }
                    Bitmap bmp = pad.renderTransparentBitmap();
                    PersonalVaultStore.saveSignature(this, nameEt.getText().toString(), bmp);
                    if (signatureBmp != null && !signatureBmp.isRecycled()) signatureBmp.recycle();
                    signatureBmp = bmp;
                    useSignature = true;
                    outputPdfFile = null;
                    if (dlgRef[0] != null) dlgRef[0].dismiss();
                    renderUi();
                });
        saveBtn.setLayoutParams(new LinearLayout.LayoutParams(0, dp(42), 1.5f));
        actRow.addView(saveBtn);
        body.addView(actRow);

        FrameLayout wrap = new FrameLayout(this);
        wrap.setPadding(dp(12), dp(8), dp(12), dp(14));
        wrap.addView(body);

        AlertDialog dlg = new AlertDialog.Builder(this).setView(wrap).create();
        dlgRef[0] = dlg;
        dlg.show();
        if (dlg.getWindow() != null) {
            Window win = dlg.getWindow();
            win.setBackgroundDrawableResource(android.R.color.transparent);
            win.setGravity(Gravity.BOTTOM);
            win.setLayout(WindowManager.LayoutParams.MATCH_PARENT, WindowManager.LayoutParams.WRAP_CONTENT);
        }
    }

    private void pickPdf() {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("application/pdf");
        startActivityForResult(i, REQ_PICK_PDF);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK || data == null || data.getData() == null) return;
        if (requestCode == REQ_PICK_PDF) {
            importPdf(data.getData());
        } else if (requestCode == REQ_SAVE_PDF) {
            saveOutputToUri(data.getData());
        }
    }

    private void importPdf(Uri uri) {
        outputPdfFile = null;
        executor.execute(() -> {
            try {
                String name = queryDisplayName(uri, "document.pdf");
                File cache = new File(getCacheDir(), "sign_src.pdf");
                try (InputStream in = getContentResolver().openInputStream(uri);
                     FileOutputStream out = new FileOutputStream(cache)) {
                    if (in == null) throw new IllegalStateException("Cannot open PDF");
                    byte[] buf = new byte[65536];
                    int n;
                    while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                    out.flush();
                }
                int pages;
                try (ParcelFileDescriptor pfd = ParcelFileDescriptor.open(cache, ParcelFileDescriptor.MODE_READ_ONLY);
                     PdfRenderer r = new PdfRenderer(pfd)) {
                    pages = r.getPageCount();
                }
                if (pages <= 0) throw new IllegalStateException("PDF ไม่มีหน้าเอกสาร");
                mainHandler.post(() -> {
                    sourcePdfFile = cache;
                    sourcePdfName = name;
                    sourcePageCount = pages;
                    currentPageIndex = 0;
                    loadPagePreviewAsync();
                });
            } catch (Exception e) {
                mainHandler.post(() -> Toast.makeText(this, "เปิด PDF ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    private void loadPagePreviewAsync() {
        final File f = sourcePdfFile;
        final int pageIdx = currentPageIndex;
        if (f == null) return;
        executor.execute(() -> {
            try (ParcelFileDescriptor pfd = ParcelFileDescriptor.open(f, ParcelFileDescriptor.MODE_READ_ONLY);
                 PdfRenderer r = new PdfRenderer(pfd);
                 PdfRenderer.Page page = r.openPage(pageIdx)) {
                float pw = Math.max(72f, page.getWidth());
                float ph = Math.max(72f, page.getHeight());
                float s = 900f / Math.max(pw, ph);
                Bitmap bmp = Bitmap.createBitmap(
                        Math.max(64, Math.round(pw * s)),
                        Math.max(64, Math.round(ph * s)),
                        Bitmap.Config.ARGB_8888);
                bmp.eraseColor(Color.WHITE);
                page.render(bmp, null, null, PdfRenderer.Page.RENDER_MODE_FOR_DISPLAY);
                mainHandler.post(() -> {
                    Bitmap old = pagePreviewBmp;
                    pagePreviewBmp = bmp;
                    if (old != null && !old.isRecycled()) old.recycle();
                    renderUi();
                });
            } catch (Exception e) {
                mainHandler.post(() -> renderUi());
            }
        });
    }

    private void startExportPdf() {
        if (isProcessing || sourcePdfFile == null) return;
        if (wmEditRef != null) watermarkText = wmEditRef.getText().toString();
        final File src = sourcePdfFile;
        final int total = sourcePageCount;
        final int targetPage = currentPageIndex;
        final boolean allPages = applyAllPages;

        isProcessing = true;
        progDone = 0;
        progTotal = total;
        outputPdfFile = null;
        renderUi();

        String ts = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
        final File outFile = new File(OcrShareProvider.getSharedDir(this), "QDoc_Signed_" + ts + ".pdf");

        executor.execute(() -> {
            final Bitmap[] scratch = new Bitmap[]{null};
            try (ParcelFileDescriptor pfd = ParcelFileDescriptor.open(src, ParcelFileDescriptor.MODE_READ_ONLY);
                 PdfRenderer r = new PdfRenderer(pfd)) {
                PdfImageBuilder.streamRenderedBitmapsAsPdf(total, 88, outFile,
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
                                if (allPages || idx == targetPage) {
                                    Canvas c = new Canvas(bmp);
                                    drawAnnotationsOnCanvas(c, rw, rh);
                                }
                                scratch[0] = bmp;
                                return bmp;
                            }
                        });
                if (scratch[0] != null && !scratch[0].isRecycled()) {
                    scratch[0].recycle();
                }
                RecentDocsStore.record(this, outFile.getName(), "เซ็น & ลายน้ำ", outFile,
                        "application/pdf", String.format(Locale.US, "%d หน้า · %s", total, sourcePdfName), "");
                mainHandler.post(() -> {
                    isProcessing = false;
                    outputPdfFile = outFile;
                    renderUi();
                });
            } catch (Exception e) {
                if (scratch[0] != null && !scratch[0].isRecycled()) {
                    scratch[0].recycle();
                }
                mainHandler.post(() -> {
                    isProcessing = false;
                    Toast.makeText(this, "สร้าง PDF ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show();
                    renderUi();
                });
            }
        });
    }

    private void launchSavePdf() {
        if (outputPdfFile == null || !outputPdfFile.exists()) return;
        Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("application/pdf");
        i.putExtra(Intent.EXTRA_TITLE, outputPdfFile.getName());
        startActivityForResult(i, REQ_SAVE_PDF);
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
