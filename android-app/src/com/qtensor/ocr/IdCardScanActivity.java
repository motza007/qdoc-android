package com.qtensor.ocr;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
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
import java.util.ArrayList;
import java.util.Collections;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Single-purpose 2-sided ID Card Scan to borderless A4 PDF activity:
 * - Supports perspective Crop/Dewarp via DocumentCropView on front & back photos
 * - Save & Load named ID Cards in PersonalVaultStore for instant reuse across transactions
 * - Live interactive A4 Preview before generating PDF (drag "สำเนาถูกต้อง + signature + date" block & resize)
 * - Diagonal parallel cross-lines with centered certification text inside the channel
 * - Bottom-anchored result bar with Save & Share
 */
public class IdCardScanActivity extends Activity {

    public static final String EXTRA_SAVED_CARD_ID = "extra_saved_card_id";

    private static final int REQ_PICK_FRONT = 601;
    private static final int REQ_PICK_BACK = 602;
    private static final int REQ_CAP_FRONT = 603;
    private static final int REQ_CAP_BACK = 604;
    private static final int REQ_CAMERA_PERM = 605;
    private static final int REQ_SAVE_PDF = 606;

    private static final int TEXT_PRIMARY = 0xFF0F172A;
    private static final int TEXT_SECONDARY = 0xFF64748B;
    private static final int ACCENT_BLUE = 0xFF2563EB;
    private static final int ACCENT_EMERALD = 0xFF059669;
    private static final int BG_SOFT = 0xFFF1F5F9;

    private Uri frontUri = null;
    private Uri backUri = null;
    private int frontRotDeg = 0;
    private int backRotDeg = 0;
    private Bitmap frontPreviewBmp = null;
    private Bitmap backPreviewBmp = null;
    private Bitmap signatureBmp = null;
    private String currentCardTitle = "บัตรประชาชน";

    private int pendingCameraSide = 0; // 0=front, 1=back
    private int cropTargetSide = -1;
    private Bitmap cropOverlayBmp = null;

    private boolean crossLines = true;
    private int filterMode = DocumentImageFilter.MODE_ORIGINAL;
    private String channelText = "ใช้สำหรับสมัครงานเท่านั้น";
    private boolean includeCertSignBlock = true;
    private boolean includeDate = true;
    private String dateText = PersonalVaultStore.todayThaiDate();
    private float sigNormX = 0.50f;
    private float sigNormY = 0.78f;
    private float sigWidthFrac = 0.24f; // 0.12 .. 0.48

    private boolean isBuilding = false;
    private File outputPdfFile = null;

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private final Handler mainHandler = new Handler(Looper.getMainLooper());

    private FrameLayout rootFrame;
    private LinearLayout topBarSaveWrap;
    private LinearLayout contentContainer;
    private LinearLayout bottomDock;
    private FrameLayout cropShell;
    private DocumentCropView cropView;
    private A4PreviewView a4PreviewRef = null;
    private EditText certEditRef = null;
    private EditText dateEditRef = null;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        signatureBmp = PersonalVaultStore.getDefaultSignatureBitmap(this);

        rootFrame = new FrameLayout(this);

        LinearLayout mainShell = new LinearLayout(this);
        mainShell.setOrientation(LinearLayout.VERTICAL);
        mainShell.setBackground(LiquidGlass.canvasBackdrop(true));
        mainShell.setFitsSystemWindows(true);

        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.HORIZONTAL);
        topBar.setGravity(Gravity.CENTER_VERTICAL);
        topBar.setPadding(dp(14), dp(12), dp(14), dp(8));

        TextView backBtn = makePillText("← กลับ", BG_SOFT, TEXT_PRIMARY);
        backBtn.setOnClickListener(v -> finish());
        topBar.addView(backBtn);

        TextView titleTv = new TextView(this);
        titleTv.setText("สแกนบัตร 2 หน้า");
        titleTv.setTextColor(TEXT_PRIMARY);
        titleTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 17f);
        titleTv.setTypeface(Typeface.DEFAULT_BOLD);
        titleTv.setGravity(Gravity.CENTER);
        titleTv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        topBar.addView(titleTv);

        topBarSaveWrap = new LinearLayout(this);
        topBarSaveWrap.setOrientation(LinearLayout.HORIZONTAL);
        topBar.addView(topBarSaveWrap);
        mainShell.addView(topBar);

        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.setLayoutParams(new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));
        contentContainer = new LinearLayout(this);
        contentContainer.setOrientation(LinearLayout.VERTICAL);
        contentContainer.setPadding(dp(16), dp(6), dp(16), dp(20));
        scroll.addView(contentContainer);
        mainShell.addView(scroll);

        bottomDock = new LinearLayout(this);
        bottomDock.setOrientation(LinearLayout.VERTICAL);
        bottomDock.setPadding(dp(16), dp(8), dp(16), dp(14));
        mainShell.addView(bottomDock);

        rootFrame.addView(mainShell, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));

        buildCropOverlay();
        rootFrame.addView(cropShell, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));

        setContentView(rootFrame);

        String preloadId = getIntent() != null ? getIntent().getStringExtra(EXTRA_SAVED_CARD_ID) : null;
        if (preloadId != null && !preloadId.isEmpty()) {
            PersonalVaultStore.SavedCard card = PersonalVaultStore.findCardById(this, preloadId);
            if (card != null) {
                loadSavedCard(card);
                return;
            }
        }
        renderUi();
    }

    @Override
    protected void onDestroy() {
        if (frontPreviewBmp != null && !frontPreviewBmp.isRecycled()) frontPreviewBmp.recycle();
        if (backPreviewBmp != null && !backPreviewBmp.isRecycled()) backPreviewBmp.recycle();
        if (signatureBmp != null && !signatureBmp.isRecycled()) signatureBmp.recycle();
        if (cropOverlayBmp != null && !cropOverlayBmp.isRecycled()) cropOverlayBmp.recycle();
        executor.shutdownNow();
        super.onDestroy();
    }

    @Override
    public void onBackPressed() {
        if (cropShell != null && cropShell.getVisibility() == View.VISIBLE) {
            closeCropOverlay();
            return;
        }
        super.onBackPressed();
    }

    private int dp(int v) {
        return LiquidGlass.dp(this, v);
    }

    private void loadSavedCard(PersonalVaultStore.SavedCard card) {
        currentCardTitle = card.name;
        frontUri = (!card.frontPath.isEmpty() && new File(card.frontPath).exists())
                ? Uri.fromFile(new File(card.frontPath)) : null;
        backUri = (!card.backPath.isEmpty() && new File(card.backPath).exists())
                ? Uri.fromFile(new File(card.backPath)) : null;
        frontRotDeg = 0;
        backRotDeg = 0;
        outputPdfFile = null;
        if (frontPreviewBmp != null && !frontPreviewBmp.isRecycled()) {
            frontPreviewBmp.recycle();
            frontPreviewBmp = null;
        }
        if (backPreviewBmp != null && !backPreviewBmp.isRecycled()) {
            backPreviewBmp.recycle();
            backPreviewBmp = null;
        }
        if (frontUri != null) reloadSlotThumb(0, false);
        if (backUri != null) reloadSlotThumb(1, false);
        if (frontUri == null && backUri == null) renderUi();
    }

    private void buildCropOverlay() {
        cropShell = new FrameLayout(this);
        cropShell.setBackgroundColor(0xFF0F172A);
        cropShell.setFitsSystemWindows(true);
        cropShell.setVisibility(View.GONE);

        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);

        LinearLayout top = new LinearLayout(this);
        top.setOrientation(LinearLayout.HORIZONTAL);
        top.setGravity(Gravity.CENTER_VERTICAL);
        top.setPadding(dp(14), dp(12), dp(14), dp(10));

        TextView cancelBtn = makePillText("ยกเลิก", 0xFF1E293B, Color.WHITE);
        cancelBtn.setOnClickListener(v -> closeCropOverlay());
        top.addView(cancelBtn);

        TextView t = new TextView(this);
        t.setText("ลาก 4 มุมให้พอดีขอบบัตร");
        t.setTextColor(Color.WHITE);
        t.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 15f);
        t.setTypeface(Typeface.DEFAULT_BOLD);
        t.setGravity(Gravity.CENTER);
        t.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        top.addView(t);

        TextView fullBtn = makePillText("เต็มรูป", 0xFF1E293B, Color.WHITE);
        fullBtn.setOnClickListener(v -> {
            if (cropView != null) cropView.resetFullQuad();
        });
        top.addView(fullBtn);
        col.addView(top);

        cropView = new DocumentCropView(this);
        cropView.setLayoutParams(new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));
        col.addView(cropView);

        LinearLayout bot = new LinearLayout(this);
        bot.setPadding(dp(16), dp(10), dp(16), dp(16));
        LinearLayout confirmBtn = LiquidGlass.vectorActionPill(
                this, R.drawable.ic_lg_check, "ยืนยันครอบตัดภาพ", ACCENT_EMERALD, Color.WHITE,
                v -> confirmCrop());
        confirmBtn.setLayoutParams(new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(48)));
        bot.addView(confirmBtn);
        col.addView(bot);

        cropShell.addView(col, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));
    }

    private void openCropOverlay(int side) {
        final Uri targetUri = (side == 0) ? frontUri : backUri;
        final int rot = (side == 0) ? frontRotDeg : backRotDeg;
        if (targetUri == null) return;
        cropTargetSide = side;
        executor.execute(() -> {
            try {
                Bitmap disp = PdfImageBuilder.decodeOrientedBitmap(this, targetUri, 1600, rot);
                final float[] quad = DocumentCropView.autoDetectDocumentQuad(disp);
                mainHandler.post(() -> {
                    if (cropOverlayBmp != null && !cropOverlayBmp.isRecycled()) cropOverlayBmp.recycle();
                    cropOverlayBmp = disp;
                    cropView.setImageBitmap(cropOverlayBmp, quad);
                    cropShell.setVisibility(View.VISIBLE);
                });
            } catch (Exception e) {
                mainHandler.post(() -> Toast.makeText(this, "เปิดหน้าครอบตัดไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_SHORT).show());
            }
        });
    }

    private void closeCropOverlay() {
        cropShell.setVisibility(View.GONE);
        if (cropOverlayBmp != null && !cropOverlayBmp.isRecycled()) {
            cropOverlayBmp.recycle();
            cropOverlayBmp = null;
        }
    }

    private void confirmCrop() {
        final int side = cropTargetSide;
        final Uri targetUri = (side == 0) ? frontUri : backUri;
        final int rot = (side == 0) ? frontRotDeg : backRotDeg;
        if (targetUri == null || cropView == null) {
            closeCropOverlay();
            return;
        }
        final float[] q = cropView.getQuadCopy();
        executor.execute(() -> {
            try {
                Bitmap full = PdfImageBuilder.decodeOrientedBitmap(this, targetUri, 2400, rot);
                Bitmap warped = DocumentCropView.warpPerspective(full, q, 1800);
                if (warped != full) full.recycle();

                String ts = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
                File outJpg = new File(getCacheDir(), "idcard_crop_" + side + "_" + ts + ".jpg");
                try (FileOutputStream fos = new FileOutputStream(outJpg)) {
                    warped.compress(Bitmap.CompressFormat.JPEG, 95, fos);
                    fos.flush();
                }

                float s = Math.min(1f, 960f / Math.max(1, Math.max(warped.getWidth(), warped.getHeight())));
                Bitmap prev = Bitmap.createScaledBitmap(warped,
                        Math.max(32, Math.round(warped.getWidth() * s)),
                        Math.max(32, Math.round(warped.getHeight() * s)), true);
                if (warped != prev) warped.recycle();

                mainHandler.post(() -> {
                    if (side == 0) {
                        frontUri = Uri.fromFile(outJpg);
                        frontRotDeg = 0;
                        if (frontPreviewBmp != null && !frontPreviewBmp.isRecycled()) frontPreviewBmp.recycle();
                        frontPreviewBmp = prev;
                    } else {
                        backUri = Uri.fromFile(outJpg);
                        backRotDeg = 0;
                        if (backPreviewBmp != null && !backPreviewBmp.isRecycled()) backPreviewBmp.recycle();
                        backPreviewBmp = prev;
                    }
                    outputPdfFile = null;
                    closeCropOverlay();
                    renderUi();
                });
            } catch (Exception e) {
                mainHandler.post(() -> {
                    closeCropOverlay();
                    Toast.makeText(this, "ครอบตัดไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show();
                });
            }
        });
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
        okTitle.setText("สร้างหน้า A4 บัตร 2 หน้าสำเร็จ");
        okTitle.setTextColor(ACCENT_EMERALD);
        okTitle.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14.5f);
        okTitle.setTypeface(Typeface.DEFAULT_BOLD);
        titleCol.addView(okTitle);

        double kb = outputPdfFile.length() / 1024.0;
        TextView okInfo = new TextView(this);
        okInfo.setText(String.format(Locale.US, "%s · A4 1 หน้า · %.0f KB", outputPdfFile.getName(), kb));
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
        if (certEditRef != null) {
            channelText = certEditRef.getText().toString();
        }
        if (dateEditRef != null) {
            dateText = dateEditRef.getText().toString();
        }
        certEditRef = null;
        dateEditRef = null;
        a4PreviewRef = null;
        contentContainer.removeAllViews();
        bottomDock.removeAllViews();
        topBarSaveWrap.removeAllViews();

        if (frontUri != null || backUri != null) {
            LinearLayout saveCardBtn = LiquidGlass.vectorActionPill(
                    this, R.drawable.ic_save, "บันทึกบัตร", 0xFFEFF6FF, ACCENT_BLUE,
                    v -> showSaveCardDialog());
            saveCardBtn.setPadding(dp(10), dp(6), dp(11), dp(6));
            topBarSaveWrap.addView(saveCardBtn);
        } else {
            View sp = new View(this);
            sp.setLayoutParams(new LinearLayout.LayoutParams(dp(58), 1));
            topBarSaveWrap.addView(sp);
        }

        // Saved cards quick loader banner if vault has cards
        List<PersonalVaultStore.SavedCard> savedCards = PersonalVaultStore.loadCards(this);
        if (!savedCards.isEmpty()) {
            LinearLayout vaultRow = LiquidGlass.vectorActionPill(
                    this, R.drawable.ic_lg_idcard,
                    String.format(Locale.US, "โหลดบัตรที่บันทึกไว้ (%d)", savedCards.size()),
                    0xFFEFF6FF, ACCENT_BLUE, v -> showLoadSavedCardDialog());
            LinearLayout.LayoutParams vrLp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(42));
            vrLp.bottomMargin = dp(10);
            vaultRow.setLayoutParams(vrLp);
            contentContainer.addView(vaultRow);
        }

        // 1) Front & Back Card Slots (with Crop + Rotate)
        contentContainer.addView(buildSlotCard(0, "ด้านหน้าบัตร", frontUri != null, frontPreviewBmp));
        contentContainer.addView(buildSlotCard(1, "ด้านหลังบัตร (ไม่บังคับ)", backUri != null, backPreviewBmp));

        // 2) Live Interactive A4 Preview BEFORE converting to PDF
        if (frontPreviewBmp != null || backPreviewBmp != null) {
            LinearLayout pvCard = makeCardBox();
            LinearLayout.LayoutParams pvLp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            pvLp.bottomMargin = dp(10);
            pvCard.setLayoutParams(pvLp);

            TextView pvHdr = new TextView(this);
            pvHdr.setText("ตัวอย่างหน้า A4 จริง (ลากวางตำแหน่งลายเซ็น + สำเนาถูกต้อง)");
            pvHdr.setTextColor(TEXT_PRIMARY);
            pvHdr.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13f);
            pvHdr.setTypeface(Typeface.DEFAULT_BOLD);
            pvHdr.setPadding(0, 0, 0, dp(8));
            pvCard.addView(pvHdr);

            A4PreviewView a4View = new A4PreviewView(this);
            a4PreviewRef = a4View;
            a4View.setLayoutParams(new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(330)));
            pvCard.addView(a4View);

            // Scan Enhance filter bar (Original / Crisp / B&W)
            LinearLayout fltTrack = new LinearLayout(this);
            fltTrack.setOrientation(LinearLayout.HORIZONTAL);
            fltTrack.setBackground(LiquidGlass.segmentedTrack(this, 12, true));
            fltTrack.setPadding(dp(4), dp(4), dp(4), dp(4));
            LinearLayout.LayoutParams ftLp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            ftLp.topMargin = dp(10);
            fltTrack.setLayoutParams(ftLp);
            String[] fLabels = new String[]{"ต้นฉบับ", "ปรับสว่างคมชัด", "ขาว-ดำสำเนา"};
            for (int fIdx = 0; fIdx < fLabels.length; fIdx++) {
                final int targetF = fIdx;
                boolean sel = (filterMode == fIdx);
                TextView ftv = new TextView(this);
                ftv.setText(fLabels[fIdx]);
                ftv.setGravity(Gravity.CENTER);
                ftv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
                ftv.setTypeface(sel ? Typeface.DEFAULT_BOLD : Typeface.DEFAULT);
                ftv.setTextColor(sel ? TEXT_PRIMARY : TEXT_SECONDARY);
                if (sel) ftv.setBackground(LiquidGlass.segmentedThumb(this, 9, true));
                ftv.setPadding(dp(6), dp(8), dp(6), dp(8));
                ftv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
                ftv.setOnClickListener(v -> {
                    if (isBuilding || filterMode == targetF) return;
                    filterMode = targetF;
                    outputPdfFile = null;
                    renderUi();
                });
                fltTrack.addView(ftv);
            }
            pvCard.addView(fltTrack);

            contentContainer.addView(pvCard);
        }

        // 3) Diagonal Cross-Channel & Signature + "สำเนาถูกต้อง" + Date Controls
        LinearLayout certCard = makeCardBox();
        LinearLayout certTop = new LinearLayout(this);
        certTop.setOrientation(LinearLayout.HORIZONTAL);
        certTop.setGravity(Gravity.CENTER_VERTICAL);

        TextView certHdr = new TextView(this);
        certHdr.setText("ขีดคร่อม & รับรองสำเนา");
        certHdr.setTextColor(TEXT_PRIMARY);
        certHdr.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14f);
        certHdr.setTypeface(Typeface.DEFAULT_BOLD);
        certHdr.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        certTop.addView(certHdr);

        TextView crossToggle = makePillText(
                crossLines ? "ขีดคร่อม: เปิด" : "ขีดคร่อม: ปิด",
                crossLines ? 0xFFECFDF5 : BG_SOFT,
                crossLines ? ACCENT_EMERALD : TEXT_SECONDARY);
        crossToggle.setOnClickListener(v -> {
            if (isBuilding) return;
            crossLines = !crossLines;
            outputPdfFile = null;
            renderUi();
        });
        certTop.addView(crossToggle);
        certCard.addView(certTop);

        EditText et = new EditText(this);
        et.setSingleLine(true);
        et.setText(channelText);
        et.setHint("ข้อความในร่องขีดคร่อม เช่น ใช้สำหรับสมัครงานเท่านั้น");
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
                channelText = s.toString();
                outputPdfFile = null;
                if (a4PreviewRef != null) a4PreviewRef.invalidate();
            }
        });
        certEditRef = et;
        certCard.addView(et);

        LinearLayout chipRow = new LinearLayout(this);
        chipRow.setOrientation(LinearLayout.HORIZONTAL);
        String[] presets = new String[]{"ใช้สำหรับสมัครงานเท่านั้น", "ติดต่อราชการเท่านั้น", "ธุรกรรมธนาคารเท่านั้น"};
        for (int i = 0; i < presets.length; i++) {
            final String pTxt = presets[i];
            TextView chip = makePillText(pTxt, BG_SOFT, ACCENT_BLUE);
            chip.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11f);
            chip.setPadding(dp(6), dp(6), dp(6), dp(6));
            chip.setGravity(Gravity.CENTER);
            LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                    0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
            if (i + 1 < presets.length) clp.rightMargin = dp(6);
            chip.setLayoutParams(clp);
            chip.setOnClickListener(v -> {
                channelText = pTxt;
                if (certEditRef != null) certEditRef.setText(pTxt);
                outputPdfFile = null;
                if (a4PreviewRef != null) a4PreviewRef.invalidate();
            });
            chipRow.addView(chip);
        }
        certCard.addView(chipRow);

        // Signature + "สำเนาถูกต้อง" + Date controls
        View sep = new View(this);
        sep.setBackgroundColor(0xFFE2E8F0);
        LinearLayout.LayoutParams sepLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, Math.max(1, dp(1)));
        sepLp.topMargin = dp(12);
        sepLp.bottomMargin = dp(12);
        sep.setLayoutParams(sepLp);
        certCard.addView(sep);

        LinearLayout sigRow = new LinearLayout(this);
        sigRow.setOrientation(LinearLayout.HORIZONTAL);
        sigRow.setGravity(Gravity.CENTER_VERTICAL);

        TextView sigLbl = new TextView(this);
        sigLbl.setText("ลายเซ็น + \"สำเนาถูกต้อง\"");
        sigLbl.setTextColor(TEXT_PRIMARY);
        sigLbl.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13.5f);
        sigLbl.setTypeface(Typeface.DEFAULT_BOLD);
        sigLbl.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        sigRow.addView(sigLbl);

        TextView sigToggle = makePillText(
                includeCertSignBlock ? "เปิดใช้งาน" : "ปิด",
                includeCertSignBlock ? 0xFFECFDF5 : BG_SOFT,
                includeCertSignBlock ? ACCENT_EMERALD : TEXT_SECONDARY);
        sigToggle.setOnClickListener(v -> {
            if (isBuilding) return;
            includeCertSignBlock = !includeCertSignBlock;
            outputPdfFile = null;
            renderUi();
        });
        sigRow.addView(sigToggle);
        certCard.addView(sigRow);

        LinearLayout sigActionRow = new LinearLayout(this);
        sigActionRow.setOrientation(LinearLayout.HORIZONTAL);
        sigActionRow.setPadding(0, dp(10), 0, 0);

        LinearLayout drawBtn = LiquidGlass.vectorActionPill(
                this, R.drawable.ic_lg_sign,
                signatureBmp == null ? "วาดลายเซ็น" : "วาดใหม่",
                0xFFEFF6FF, ACCENT_BLUE, v -> showSignaturePadDialog());
        drawBtn.setLayoutParams(new LinearLayout.LayoutParams(0, dp(40), 1f));
        sigActionRow.addView(drawBtn);

        List<PersonalVaultStore.SavedSignature> savedSigs = PersonalVaultStore.loadSignatures(this);
        if (!savedSigs.isEmpty()) {
            View sg = new View(this);
            sg.setLayoutParams(new LinearLayout.LayoutParams(dp(8), 1));
            sigActionRow.addView(sg);

            LinearLayout pickSigBtn = LiquidGlass.vectorActionPill(
                    this, R.drawable.ic_lg_history, "เลือกลายเซ็น (" + savedSigs.size() + ")",
                    BG_SOFT, TEXT_PRIMARY, v -> showSignaturePickerDialog());
            pickSigBtn.setLayoutParams(new LinearLayout.LayoutParams(0, dp(40), 1.1f));
            sigActionRow.addView(pickSigBtn);
        }
        certCard.addView(sigActionRow);

        if (includeCertSignBlock) {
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
            sb.setMax(36); // 12% .. 48%
            sb.setProgress(Math.max(0, Math.min(36, Math.round(sigWidthFrac * 100f) - 12)));
            LinearLayout.LayoutParams sbLp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
            sbLp.leftMargin = dp(8);
            sb.setLayoutParams(sbLp);
            sb.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
                @Override
                public void onProgressChanged(SeekBar seekBar, int progress, boolean fromUser) {
                    sigWidthFrac = (12 + progress) / 100f;
                    sizeLbl.setText(String.format(Locale.US, "ขนาดลายเซ็น %d%%", 12 + progress));
                    outputPdfFile = null;
                    if (a4PreviewRef != null) a4PreviewRef.invalidate();
                }
                @Override public void onStartTrackingTouch(SeekBar seekBar) {}
                @Override public void onStopTrackingTouch(SeekBar seekBar) {}
            });
            sliderRow.addView(sb);
            certCard.addView(sliderRow);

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
                if (isBuilding) return;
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
                        if (a4PreviewRef != null) a4PreviewRef.invalidate();
                    }
                });
                dateEditRef = dtEt;
                dateRow.addView(dtEt);
            }
            certCard.addView(dateRow);
        }

        contentContainer.addView(certCard);

        // Bottom Dock
        if (isBuilding) {
            bottomDock.setVisibility(View.VISIBLE);
            ProgressBar pb = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
            pb.setIndeterminate(true);
            pb.setLayoutParams(new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(8)));
            bottomDock.addView(pb);
        } else if (frontUri != null || backUri != null || (outputPdfFile != null && outputPdfFile.exists())) {
            bottomDock.setVisibility(View.VISIBLE);
            if (outputPdfFile != null && outputPdfFile.exists()) {
                LinearLayout doneCard = buildDoneCard();
                LinearLayout.LayoutParams dcLp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                dcLp.bottomMargin = dp(8);
                doneCard.setLayoutParams(dcLp);
                bottomDock.addView(doneCard);
            }
            if (frontUri != null || backUri != null) {
                LinearLayout buildBtn = LiquidGlass.vectorActionPill(
                        this, R.drawable.ic_lg_idcard, "จัดวางลงหน้า A4 เป็น PDF",
                        ACCENT_EMERALD, Color.WHITE, v -> startBuildA4Pdf());
                buildBtn.setLayoutParams(new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT, dp(46)));
                bottomDock.addView(buildBtn);
            }
        } else {
            bottomDock.setVisibility(View.GONE);
        }
    }

    private LinearLayout buildSlotCard(int side, String label, boolean hasImage, Bitmap thumb) {
        LinearLayout card = makeCardBox();
        LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        clp.bottomMargin = dp(10);
        card.setLayoutParams(clp);

        LinearLayout hdr = new LinearLayout(this);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        hdr.setGravity(Gravity.CENTER_VERTICAL);

        TextView t = new TextView(this);
        t.setText(label);
        t.setTextColor(TEXT_PRIMARY);
        t.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14f);
        t.setTypeface(Typeface.DEFAULT_BOLD);
        t.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        hdr.addView(t);

        if (hasImage) {
            TextView cropBtn = makePillText("ครอบตัด", 0xFFEFF6FF, ACCENT_BLUE);
            cropBtn.setPadding(dp(10), dp(5), dp(10), dp(5));
            cropBtn.setOnClickListener(v -> {
                if (!isBuilding) openCropOverlay(side);
            });
            hdr.addView(cropBtn);
            hdr.addView(makeVectorSquare(R.drawable.ic_rotate_cw, BG_SOFT, TEXT_PRIMARY, !isBuilding, v -> {
                if (side == 0) frontRotDeg = (frontRotDeg + 90) % 360;
                else backRotDeg = (backRotDeg + 90) % 360;
                outputPdfFile = null;
                reloadSlotThumb(side, false);
            }));
        }
        card.addView(hdr);

        if (thumb != null && !thumb.isRecycled()) {
            ImageView iv = new ImageView(this);
            iv.setImageBitmap(thumb);
            iv.setScaleType(ImageView.ScaleType.FIT_CENTER);
            iv.setBackground(LiquidGlass.solidPill(this, 10, BG_SOFT));
            iv.setClipToOutline(true);
            LinearLayout.LayoutParams ilp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(116));
            ilp.topMargin = dp(8);
            ilp.bottomMargin = dp(10);
            iv.setLayoutParams(ilp);
            card.addView(iv);
        } else {
            TextView placeholder = new TextView(this);
            placeholder.setText("ยังไม่ได้เลือกภาพบัตร");
            placeholder.setTextColor(TEXT_SECONDARY);
            placeholder.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
            placeholder.setGravity(Gravity.CENTER);
            placeholder.setBackground(LiquidGlass.solidPill(this, 10, BG_SOFT));
            placeholder.setPadding(dp(12), dp(20), dp(12), dp(20));
            LinearLayout.LayoutParams plp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            plp.topMargin = dp(8);
            plp.bottomMargin = dp(10);
            placeholder.setLayoutParams(plp);
            card.addView(placeholder);
        }

        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);

        LinearLayout camBtn = LiquidGlass.vectorActionPill(
                this, R.drawable.ic_lg_camera, "ถ่ายภาพ", 0xFFEFF6FF, ACCENT_BLUE, v -> launchCameraSide(side));
        camBtn.setLayoutParams(new LinearLayout.LayoutParams(0, dp(40), 1f));
        row.addView(camBtn);

        View g = new View(this);
        g.setLayoutParams(new LinearLayout.LayoutParams(dp(8), 1));
        row.addView(g);

        LinearLayout pickBtn = LiquidGlass.vectorActionPill(
                this, R.drawable.ic_image, "เลือกรูป", BG_SOFT, TEXT_PRIMARY, v -> pickImageSide(side));
        pickBtn.setLayoutParams(new LinearLayout.LayoutParams(0, dp(40), 1f));
        row.addView(pickBtn);

        card.addView(row);
        return card;
    }

    /** Shared pure borderless composition logic used identically by Live Preview and PDF export. */
    private void composeA4OntoCanvas(Canvas canvas, int w, int h, Bitmap fBmp, Bitmap bBmp) {
        canvas.drawColor(Color.WHITE);

        float cardW = w * 0.58f;
        float cardH = cardW / 1.586f;
        float left = (w - cardW) * 0.5f;
        float topFront = h * 0.13f;
        float topBack = topFront + cardH + h * 0.06f;

        Paint imgPaint = new Paint(Paint.FILTER_BITMAP_FLAG);
        android.graphics.ColorMatrixColorFilter cf = DocumentImageFilter.createColorFilter(filterMode);
        if (cf != null) imgPaint.setColorFilter(cf);

        if (fBmp != null && !fBmp.isRecycled()) {
            drawFitInside(canvas, fBmp, new RectF(left, topFront, left + cardW, topFront + cardH), imgPaint);
        }
        if (bBmp != null && !bBmp.isRecycled()) {
            float top = (fBmp != null && !fBmp.isRecycled()) ? topBack : topFront;
            drawFitInside(canvas, bBmp, new RectF(left, top, left + cardW, top + cardH), imgPaint);
        }

        float centerY = (fBmp != null && bBmp != null) ? (topFront + cardH * 0.92f) : (topFront + cardH * 0.52f);
        LiquidGlass.drawDiagonalChannelStamp(
                canvas,
                w * 0.5f,
                centerY,
                w * 0.78f,
                -24f,
                channelText,
                w * 0.028f,
                crossLines,
                0xCC1E3A8A);

        // Signature certification block: ALWAYS draws "สำเนาถูกต้อง" paired with signature & optional date
        if (includeCertSignBlock) {
            float cx = Math.max(w * 0.14f, Math.min(w * 0.86f, sigNormX * w));
            float cy = Math.max(h * 0.10f, Math.min(h * 0.88f, sigNormY * h));

            Paint cp = new Paint(Paint.ANTI_ALIAS_FLAG);
            cp.setColor(0xFF1E3A8A);
            cp.setTypeface(Typeface.DEFAULT_BOLD);
            float labelPx = Math.max(12f, w * 0.028f);
            cp.setTextSize(labelPx);
            cp.setTextAlign(Paint.Align.CENTER);

            String dateLine = (includeDate && dateText != null && !dateText.trim().isEmpty())
                    ? ("วันที่ " + dateText.trim()) : "";

            if (signatureBmp != null && !signatureBmp.isRecycled()) {
                float drawW = w * sigWidthFrac;
                float aspect = (float) signatureBmp.getHeight() / Math.max(1f, (float) signatureBmp.getWidth());
                float drawH = drawW * aspect;
                float blockGap = labelPx * 0.45f;
                float textY = cy - drawH * 0.5f - blockGap;
                canvas.drawText("สำเนาถูกต้อง", cx, textY, cp);

                RectF sRect = new RectF(cx - drawW * 0.5f, cy - drawH * 0.5f,
                        cx + drawW * 0.5f, cy + drawH * 0.5f);
                canvas.drawBitmap(signatureBmp, null, sRect, new Paint(Paint.FILTER_BITMAP_FLAG));

                if (!dateLine.isEmpty()) {
                    Paint dpPaint = new Paint(cp);
                    dpPaint.setTypeface(Typeface.DEFAULT);
                    dpPaint.setTextSize(labelPx * 0.86f);
                    canvas.drawText(dateLine, cx, cy + drawH * 0.5f + labelPx * 1.15f, dpPaint);
                }
            } else {
                canvas.drawText("สำเนาถูกต้อง", cx, cy, cp);
                if (!dateLine.isEmpty()) {
                    Paint dpPaint = new Paint(cp);
                    dpPaint.setTypeface(Typeface.DEFAULT);
                    dpPaint.setTextSize(labelPx * 0.86f);
                    canvas.drawText(dateLine, cx, cy + labelPx * 1.25f, dpPaint);
                }
            }
        }
    }

    private void showSaveCardDialog() {
        if (frontUri == null && backUri == null) return;
        if (!PersonalVaultStore.canSaveMoreCards(this)) {
            ProEntitlementManager.showProUpgradeBottomSheet(
                    this,
                    "โหมดทดลองใช้บันทึกบัตรได้สูงสุด 1 ใบ (ลบใบเดิมในเอกสารส่วนตัวหรืออัปเกรด Pro เพื่อบันทึกไม่จำกัด)",
                    this::renderUi);
            return;
        }
        LinearLayout body = new LinearLayout(this);
        body.setOrientation(LinearLayout.VERTICAL);
        body.setBackground(LiquidGlass.surface(this, 20, true, 0, false));
        body.setPadding(dp(16), dp(16), dp(16), dp(16));

        TextView title = new TextView(this);
        title.setText("บันทึกบัตรไว้ในเอกสารส่วนตัว");
        title.setTextColor(TEXT_PRIMARY);
        title.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 15.5f);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        body.addView(title);

        TextView sub = new TextView(this);
        sub.setText("บันทึกไว้เรียกใช้ซ้ำเวลาทำธุรกรรมต่าง ๆ ได้ทันที โดยไม่ต้องถ่ายใหม่");
        sub.setTextColor(TEXT_SECONDARY);
        sub.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
        sub.setPadding(0, dp(4), 0, dp(10));
        body.addView(sub);

        EditText nameEt = new EditText(this);
        nameEt.setSingleLine(true);
        nameEt.setText(currentCardTitle);
        nameEt.setHint("ตั้งชื่อบัตร เช่น สำเนาบัตรประชาชน");
        nameEt.setTextColor(TEXT_PRIMARY);
        nameEt.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14f);
        nameEt.setBackground(LiquidGlass.surface(this, 10, true, 0, false));
        nameEt.setPadding(dp(12), dp(10), dp(12), dp(10));
        body.addView(nameEt);

        LinearLayout chipRow = new LinearLayout(this);
        chipRow.setOrientation(LinearLayout.HORIZONTAL);
        chipRow.setPadding(0, dp(8), 0, dp(12));
        String[] names = new String[]{"บัตรประชาชน", "ใบขับขี่", "บัตรข้าราชการ"};
        for (int i = 0; i < names.length; i++) {
            final String nm = names[i];
            TextView ch = makePillText(nm, BG_SOFT, ACCENT_BLUE);
            ch.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11.5f);
            ch.setGravity(Gravity.CENTER);
            LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                    0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
            if (i + 1 < names.length) clp.rightMargin = dp(6);
            ch.setLayoutParams(clp);
            ch.setOnClickListener(v -> nameEt.setText(nm));
            chipRow.addView(ch);
        }
        body.addView(chipRow);

        final AlertDialog[] dlgRef = new AlertDialog[1];
        LinearLayout saveBtn = LiquidGlass.vectorActionPill(
                this, R.drawable.ic_save, "บันทึกลงเอกสารส่วนตัว", ACCENT_EMERALD, Color.WHITE, v -> {
                    String cardName = nameEt.getText().toString().trim();
                    if (cardName.isEmpty()) cardName = "บัตรประชาชน";
                    final String finalName = cardName;
                    final Uri fU = frontUri;
                    final Uri bU = backUri;
                    final int fR = frontRotDeg;
                    final int bR = backRotDeg;
                    if (dlgRef[0] != null) dlgRef[0].dismiss();
                    executor.execute(() -> {
                        Bitmap fb = null, bb = null;
                        try {
                            if (fU != null) fb = PdfImageBuilder.decodeOrientedBitmap(this, fU, 1600, fR);
                            if (bU != null) bb = PdfImageBuilder.decodeOrientedBitmap(this, bU, 1600, bR);
                            PersonalVaultStore.SavedCard saved = PersonalVaultStore.saveCard(this, finalName, fb, bb);
                            mainHandler.post(() -> {
                                currentCardTitle = finalName;
                                Toast.makeText(this,
                                        saved != null ? ("บันทึก \"" + saved.name + "\" ลงเอกสารส่วนตัวแล้ว") : "บันทึกไม่สำเร็จ",
                                        Toast.LENGTH_SHORT).show();
                                renderUi();
                            });
                        } catch (Exception e) {
                            mainHandler.post(() -> Toast.makeText(this, "บันทึกไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show());
                        } finally {
                            if (fb != null && !fb.isRecycled()) fb.recycle();
                            if (bb != null && !bb.isRecycled()) bb.recycle();
                        }
                    });
                });
        saveBtn.setLayoutParams(new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(44)));
        body.addView(saveBtn);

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

    private void showLoadSavedCardDialog() {
        List<PersonalVaultStore.SavedCard> list = PersonalVaultStore.loadCards(this);
        if (list.isEmpty()) return;

        LinearLayout body = new LinearLayout(this);
        body.setOrientation(LinearLayout.VERTICAL);
        body.setBackground(LiquidGlass.surface(this, 20, true, 0, false));
        body.setPadding(dp(16), dp(16), dp(16), dp(16));

        TextView title = new TextView(this);
        title.setText("เลือกบัตรที่บันทึกไว้");
        title.setTextColor(TEXT_PRIMARY);
        title.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 15.5f);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        title.setPadding(0, 0, 0, dp(10));
        body.addView(title);

        final AlertDialog[] dlgRef = new AlertDialog[1];
        ScrollView sv = new ScrollView(this);
        sv.setLayoutParams(new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, Math.min(dp(320), dp(86 * list.size() + 20))));
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        for (PersonalVaultStore.SavedCard c : list) {
            LinearLayout row = new LinearLayout(this);
            row.setOrientation(LinearLayout.HORIZONTAL);
            row.setGravity(Gravity.CENTER_VERTICAL);
            row.setBackground(LiquidGlass.solidPill(this, 12, BG_SOFT));
            row.setPadding(dp(10), dp(10), dp(10), dp(10));
            LinearLayout.LayoutParams rlp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            rlp.bottomMargin = dp(8);
            row.setLayoutParams(rlp);

            if (!c.frontPath.isEmpty() && new File(c.frontPath).exists()) {
                ImageView iv = new ImageView(this);
                Bitmap tb = BitmapFactory.decodeFile(c.frontPath);
                if (tb != null) iv.setImageBitmap(tb);
                iv.setScaleType(ImageView.ScaleType.CENTER_CROP);
                LinearLayout.LayoutParams ilp = new LinearLayout.LayoutParams(dp(54), dp(36));
                ilp.rightMargin = dp(10);
                iv.setLayoutParams(ilp);
                row.addView(iv);
            }
            TextView tv = new TextView(this);
            tv.setText(c.name);
            tv.setTextColor(TEXT_PRIMARY);
            tv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13.5f);
            tv.setTypeface(Typeface.DEFAULT_BOLD);
            tv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
            row.addView(tv);

            TextView pickLbl = makePillText("เลือกใช้", 0xFFEFF6FF, ACCENT_BLUE);
            row.addView(pickLbl);

            row.setOnClickListener(v -> {
                if (dlgRef[0] != null) dlgRef[0].dismiss();
                loadSavedCard(c);
            });
            col.addView(row);
        }
        sv.addView(col);
        body.addView(sv);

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

    private void showSignaturePickerDialog() {
        List<PersonalVaultStore.SavedSignature> list = PersonalVaultStore.loadSignatures(this);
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
                        includeCertSignBlock = true;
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

    private final class A4PreviewView extends View {
        private final Paint borderPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final RectF paperRect = new RectF();

        A4PreviewView(Context ctx) {
            super(ctx);
            borderPaint.setColor(0xFFCBD5E1);
            borderPaint.setStyle(Paint.Style.STROKE);
            borderPaint.setStrokeWidth(dp(1));
        }

        @Override
        protected void onDraw(Canvas canvas) {
            super.onDraw(canvas);
            float vw = getWidth();
            float vh = getHeight();
            float a4Ratio = 1654f / 2339f;
            float pw = Math.min(vw - dp(4), (vh - dp(4)) * a4Ratio);
            float ph = pw / a4Ratio;
            float left = (vw - pw) * 0.5f;
            float top = (vh - ph) * 0.5f;
            paperRect.set(left, top, left + pw, top + ph);

            canvas.save();
            canvas.translate(left, top);
            canvas.clipRect(0f, 0f, pw, ph);
            composeA4OntoCanvas(canvas, Math.round(pw), Math.round(ph), frontPreviewBmp, backPreviewBmp);
            canvas.restore();

            canvas.drawRect(paperRect, borderPaint);
        }

        @Override
        public boolean onTouchEvent(MotionEvent event) {
            if (!includeCertSignBlock || paperRect.width() <= 10f) return false;
            int act = event.getActionMasked();
            if (act == MotionEvent.ACTION_DOWN || act == MotionEvent.ACTION_MOVE) {
                getParent().requestDisallowInterceptTouchEvent(true);
                sigNormX = Math.max(0.14f, Math.min(0.86f, (event.getX() - paperRect.left) / paperRect.width()));
                sigNormY = Math.max(0.10f, Math.min(0.88f, (event.getY() - paperRect.top) / paperRect.height()));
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
        private final List<Path> paths = new ArrayList<>();
        private final List<Integer> colors = new ArrayList<>();
        private int activeColor = 0xFF0F172A;
        private boolean hasInk = false;

        SignaturePadView(Context ctx) {
            super(ctx);
            paint.setColor(0xFF0F172A);
            paint.setStyle(Paint.Style.STROKE);
            paint.setStrokeCap(Paint.Cap.ROUND);
            paint.setStrokeJoin(Paint.Join.ROUND);
            paint.setStrokeWidth(LiquidGlass.dp(ctx, 4));
        }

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
                    includeCertSignBlock = true;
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

    private void launchCameraSide(int side) {
        if (isBuilding) return;
        pendingCameraSide = side;
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.CAMERA}, REQ_CAMERA_PERM);
            return;
        }
        String ts = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
        File outFile = new File(getCacheDir(), "idcard_" + side + "_" + ts + ".jpg");
        Intent i = new Intent(this, DocumentCameraActivity.class);
        i.putExtra(DocumentCameraActivity.EXTRA_OUTPUT_PATH, outFile.getAbsolutePath());
        startActivityForResult(i, side == 0 ? REQ_CAP_FRONT : REQ_CAP_BACK);
    }

    private void pickImageSide(int side) {
        if (isBuilding) return;
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("image/*");
        startActivityForResult(i, side == 0 ? REQ_PICK_FRONT : REQ_PICK_BACK);
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == REQ_CAMERA_PERM && grantResults.length > 0
                && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            launchCameraSide(pendingCameraSide);
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK || data == null) return;
        if (requestCode == REQ_PICK_FRONT && data.getData() != null) {
            frontUri = data.getData();
            frontRotDeg = 0;
            outputPdfFile = null;
            reloadSlotThumb(0, false);
        } else if (requestCode == REQ_PICK_BACK && data.getData() != null) {
            backUri = data.getData();
            backRotDeg = 0;
            outputPdfFile = null;
            reloadSlotThumb(1, false);
        } else if (requestCode == REQ_CAP_FRONT) {
            String p = data.getStringExtra(DocumentCameraActivity.EXTRA_OUTPUT_PATH);
            if (p != null) {
                frontUri = Uri.fromFile(new File(p));
                frontRotDeg = 0;
                outputPdfFile = null;
                reloadSlotThumb(0, true);
            }
        } else if (requestCode == REQ_CAP_BACK) {
            String p = data.getStringExtra(DocumentCameraActivity.EXTRA_OUTPUT_PATH);
            if (p != null) {
                backUri = Uri.fromFile(new File(p));
                backRotDeg = 0;
                outputPdfFile = null;
                reloadSlotThumb(1, true);
            }
        } else if (requestCode == REQ_SAVE_PDF && data.getData() != null) {
            saveOutputToUri(data.getData());
        }
    }

    private void reloadSlotThumb(int side, boolean openCropAfter) {
        Uri uri = (side == 0) ? frontUri : backUri;
        int rot = (side == 0) ? frontRotDeg : backRotDeg;
        if (uri == null) return;
        executor.execute(() -> {
            try {
                Bitmap b = PdfImageBuilder.decodeOrientedBitmap(this, uri, 960, rot);
                mainHandler.post(() -> {
                    if (side == 0) {
                        if (frontPreviewBmp != null && !frontPreviewBmp.isRecycled()) frontPreviewBmp.recycle();
                        frontPreviewBmp = b;
                    } else {
                        if (backPreviewBmp != null && !backPreviewBmp.isRecycled()) backPreviewBmp.recycle();
                        backPreviewBmp = b;
                    }
                    renderUi();
                    if (openCropAfter) openCropOverlay(side);
                });
            } catch (Exception ignored) {}
        });
    }

    private void startBuildA4Pdf() {
        if (isBuilding || (frontUri == null && backUri == null)) return;
        if (certEditRef != null) channelText = certEditRef.getText().toString();
        if (dateEditRef != null) dateText = dateEditRef.getText().toString();

        final Uri fUri = frontUri;
        final Uri bUri = backUri;
        final int fRot = frontRotDeg;
        final int bRot = backRotDeg;

        isBuilding = true;
        outputPdfFile = null;
        renderUi();

        executor.execute(() -> {
            Bitmap a4 = null;
            Bitmap frontFull = null;
            Bitmap backFull = null;
            try {
                final int a4W = 1654;
                final int a4H = 2339;
                a4 = Bitmap.createBitmap(a4W, a4H, Bitmap.Config.ARGB_8888);
                Canvas canvas = new Canvas(a4);

                if (fUri != null) {
                    frontFull = PdfImageBuilder.decodeOrientedBitmap(this, fUri, 1400, fRot);
                }
                if (bUri != null) {
                    backFull = PdfImageBuilder.decodeOrientedBitmap(this, bUri, 1400, bRot);
                }
                composeA4OntoCanvas(canvas, a4W, a4H, frontFull, backFull);

                String ts = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
                File outFile = new File(OcrShareProvider.getSharedDir(this), "QDoc_IDCard_" + ts + ".pdf");
                PdfImageBuilder.writeBitmapsAsPdf(Collections.singletonList(a4), 90, outFile, null);
                RecentDocsStore.record(this, outFile.getName(), "สแกนบัตร 2 หน้า", outFile,
                        "application/pdf", currentCardTitle + " · A4 1 หน้า", "");

                mainHandler.post(() -> {
                    isBuilding = false;
                    outputPdfFile = outFile;
                    renderUi();
                });
            } catch (Exception e) {
                mainHandler.post(() -> {
                    isBuilding = false;
                    Toast.makeText(this, "สร้าง PDF ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show();
                    renderUi();
                });
            } finally {
                if (frontFull != null && !frontFull.isRecycled()) frontFull.recycle();
                if (backFull != null && !backFull.isRecycled()) backFull.recycle();
                if (a4 != null && !a4.isRecycled()) a4.recycle();
            }
        });
    }

    private static void drawFitInside(Canvas canvas, Bitmap bmp, RectF box, Paint paint) {
        float bw = bmp.getWidth();
        float bh = bmp.getHeight();
        float s = Math.min(box.width() / bw, box.height() / bh);
        float dw = bw * s;
        float dh = bh * s;
        float x = box.left + (box.width() - dw) * 0.5f;
        float y = box.top + (box.height() - dh) * 0.5f;
        canvas.drawBitmap(bmp, null, new RectF(x, y, x + dw, y + dh), paint);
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
}
