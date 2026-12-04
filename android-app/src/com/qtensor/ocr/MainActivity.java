package com.qtensor.ocr;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.ContentValues;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.res.ColorStateList;
import android.database.Cursor;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.graphics.pdf.PdfRenderer;
import android.media.ExifInterface;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.ParcelFileDescriptor;
import android.os.SystemClock;
import android.provider.MediaStore;
import android.provider.OpenableColumns;
import android.text.TextUtils;
import android.util.Log;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.View;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.HorizontalScrollView;
import android.widget.ImageView;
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
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

public class MainActivity extends Activity {

    private static final int REQ_PICK_DOC = 101;
    private static final int REQ_CAMERA_CAPTURE = 103;
    private static final int REQ_CAMERA_PERM = 104;
    private static final int REQ_SAVE_DOCX = 107;
    private static final int REQ_SAVE_TXT = 108;
    private static final int REQ_IMAGE_TO_PDF = 109;
    private static final int REQ_PICK_PDF_FOR_DOCX = 110;
    private static final int REQ_SAVE_CONVERTED_DOCX = 111;
    private static final int REQ_PICK_DOCX_FOR_PDF = 112;
    private static final int REQ_SAVE_CONVERTED_PDF = 113;
    private static final int REQ_PICK_FOR_EXCEL = 114;
    private static final int REQ_SAVE_CONVERTED_XLSX = 115;

    private static final int TEXT_PRIMARY = 0xFF0F172A;
    private static final int TEXT_SECONDARY = 0xFF475569;
    private static final int BORDER_SUBTLE = 0xFFE2E8F0;
    private static final int ACCENT_BLUE = 0xFF2563EB;
    private static final int ACCENT_EMERALD = 0xFF10B981;
    private static final int ACCENT_EMERALD_DARK = 0xFF047857;
    private static final int ACCENT_RED = 0xFFEF4444;
    private static final int ACCENT_AMBER = 0xFFB45309;
    private static final int BG_SURFACE = 0xFFF1F5F9;

    private final Handler mainHandler = new Handler(Looper.getMainLooper());
    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private final ExecutorService nlpExecutor = Executors.newSingleThreadExecutor();

    private static final class NlpEntityItem {
        final String label;
        final String text;
        NlpEntityItem(String label, String text) {
            this.label = label;
            this.text = text;
        }
    }

    private ModelCatalogManager catalog;
    private ProEntitlementManager proManager;
    private long nativeHandle = 0L;
    private ModelCatalogManager.ModelKind loadedKind = null;
    private boolean nlpReady = false;
    private boolean layoutReady = false;
    private boolean tableReady = false;
    private boolean modelLoading = false;
    private volatile boolean isOcrRunning = false;
    private volatile boolean cancelRequested = false;
    private String pendingProReason = "";

    // Universal scan preset (false = เร็ว · แนะนำ, true = ละเอียด)
    private boolean detailedMode = false;

    // Input state
    private boolean isPdf = false;
    private File currentInputFile = null;
    private File ocrPreFilterSourceFile = null;
    private int ocrImageFilterMode = DocumentImageFilter.MODE_ORIGINAL;
    private String currentDisplayName = "";
    private Bitmap previewThumbBmp = null;
    private int previewImgW = 0;
    private int previewImgH = 0;
    private int pdfPageCount = 0;
    private int pdfPreviewIndex = 0;
    private final Set<Integer> selectedPdfPages = new HashSet<>();
    private Uri pendingCameraUri = null;

    // Scan telemetry & output
    private int ocrProgressPct = 0;
    private String ocrStatusText = "";
    private String ocrLiveSpeedText = "";
    private String rawScanMarkdown = "";
    private String cleanScanText = "";
    private volatile boolean pdpaMaskEnabled = false;
    private volatile boolean isNlpRunning = false;
    private volatile long nlpScanGen = 0L;
    private boolean nlpCardExpanded = false;
    private List<NlpEntityItem> nlpEntities = new ArrayList<>();
    private String maskedScanMarkdown = "";
    private String maskedCleanText = "";
    private String nlpSuggestedName = "";
    private String nlpStatusMsg = "";

    // Layout containers
    private FrameLayout rootFrame;
    private LinearLayout homeShell;
    private LinearLayout catalogShell;
    private LinearLayout proShell;
    private LinearLayout previewFullShell;
    private LinearLayout cropShell;
    private LinearLayout ocrPageBox;
    private DocumentCropView cropView;
    private File originalCropSourceFile = null;
    private Bitmap cropOverlayBmp = null;

    // Full-screen zoom preview refs
    private LinearLayout previewFullActionRow;
    private ZoomableDocWebView previewFullWeb;

    // Header pills
    private LinearLayout proTopPill;
    private ImageView proTopIcon;
    private TextView proTopLabel;
    private LinearLayout modelPill;
    private View modelDotView;
    private TextView modelPillLabel;

    // Live UI refs inside ocrPageBox
    private TextView ocrPhaseTv;
    private TextView ocrSpeedTv;
    private ProgressBar ocrProgressBar;
    private LinearLayout ocrResultBox;

    // Unified Catalog UI refs
    private TextView catDualBadge;
    private TextView catDualFilesInfo;
    private TextView catDualBtn;
    private ProgressBar catProgress;
    private TextView catStatusText;

    // Pro Paywall UI refs
    private TextView proReasonTv;
    private TextView proStatusBadge;
    private TextView proPrimaryBtn;
    private TextView proResetBtn;
    private File lastConvertedDocxFile = null;
    private File lastConvertedPdfFile = null;
    private File lastConvertedXlsxFile = null;
    private int mainTabIndex = 0; // 0 = สแกน OCR, 1 = เครื่องมือ

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        catalog = new ModelCatalogManager(this);
        proManager = new ProEntitlementManager(this);

        buildRootShell();
        setContentView(rootFrame);

        executor.execute(() -> {
            nativeHandle = QTensorOcrNative.nativeCreate(4);
            installAndLoadAllInternal();
        });
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (previewThumbBmp != null && !previewThumbBmp.isRecycled()) {
            previewThumbBmp.recycle();
        }
        if (cropOverlayBmp != null && !cropOverlayBmp.isRecycled()) {
            cropOverlayBmp.recycle();
        }
        nlpExecutor.shutdown();
        executor.execute(() -> {
            try {
                nlpExecutor.awaitTermination(600, TimeUnit.MILLISECONDS);
            } catch (InterruptedException ignored) {}
            if (nativeHandle != 0L) {
                QTensorOcrNative.nativeDestroy(nativeHandle);
                nativeHandle = 0L;
            }
        });
        executor.shutdown();
    }

    @Override
    public void onBackPressed() {
        if (cropShell != null && cropShell.getVisibility() == View.VISIBLE) {
            showCropOverlay(false);
            return;
        }
        if (previewFullShell != null && previewFullShell.getVisibility() == View.VISIBLE) {
            showFullPreview(false);
            return;
        }
        if (proShell != null && proShell.getVisibility() == View.VISIBLE) {
            showProPaywall(false, null);
            return;
        }
        if (catalogShell != null && catalogShell.getVisibility() == View.VISIBLE) {
            showCatalog(false);
            return;
        }
        super.onBackPressed();
    }

    private int dp(int v) {
        return LiquidGlass.dp(this, v);
    }

    private GradientDrawable pillBg(int fill, int stroke, int radiusDp) {
        GradientDrawable gd = new GradientDrawable();
        gd.setColor(fill);
        gd.setCornerRadius(dp(radiusDp));
        if (stroke != 0) gd.setStroke(Math.max(1, dp(1)), stroke);
        return gd;
    }

    private void buildRootShell() {
        rootFrame = new FrameLayout(this);
        rootFrame.setBackground(LiquidGlass.canvasBackdrop(true));

        // ---------------- HOME SHELL ----------------
        homeShell = new LinearLayout(this);
        homeShell.setOrientation(LinearLayout.VERTICAL);

        // Top Bar (matches QTensor Chat clean architectural top bar + Model status pill)
        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.HORIZONTAL);
        topBar.setGravity(Gravity.CENTER_VERTICAL);
        topBar.setPadding(dp(16), dp(12), dp(16), dp(10));

        LinearLayout titleCol = new LinearLayout(this);
        titleCol.setOrientation(LinearLayout.VERTICAL);
        titleCol.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        TextView topTitle = new TextView(this);
        topTitle.setText("QDoc");
        topTitle.setTextColor(TEXT_PRIMARY);
        topTitle.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 18f);
        topTitle.setTypeface(Typeface.create("sans-serif-medium", Typeface.BOLD));

        TextView topSub = new TextView(this);
        topSub.setText("สแกนเอกสาร PDF & OCR ออฟไลน์");
        topSub.setTextColor(TEXT_SECONDARY);
        topSub.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11.5f);

        titleCol.addView(topTitle);
        titleCol.addView(topSub);

        proTopPill = new LinearLayout(this);
        proTopPill.setOrientation(LinearLayout.HORIZONTAL);
        proTopPill.setGravity(Gravity.CENTER_VERTICAL);
        proTopPill.setPadding(dp(10), dp(6), dp(10), dp(6));
        proTopPill.setClickable(true);
        proTopPill.setFocusable(true);
        proTopPill.setOnClickListener(v -> showProPaywall(true, null));
        LinearLayout.LayoutParams ppLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        ppLp.rightMargin = dp(8);
        proTopPill.setLayoutParams(ppLp);

        proTopIcon = new ImageView(this);
        proTopIcon.setImageResource(R.drawable.ic_crown);
        LinearLayout.LayoutParams ptiLp = new LinearLayout.LayoutParams(dp(14), dp(14));
        ptiLp.rightMargin = dp(5);
        proTopIcon.setLayoutParams(ptiLp);

        proTopLabel = new TextView(this);
        proTopLabel.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11.5f);
        proTopLabel.setTypeface(Typeface.DEFAULT_BOLD);
        proTopLabel.setMaxLines(1);

        proTopPill.addView(proTopIcon);
        proTopPill.addView(proTopLabel);

        modelPill = new LinearLayout(this);
        modelPill.setOrientation(LinearLayout.HORIZONTAL);
        modelPill.setGravity(Gravity.CENTER_VERTICAL);
        modelPill.setPadding(dp(11), dp(6), dp(11), dp(6));
        modelPill.setClickable(true);
        modelPill.setFocusable(true);
        modelPill.setOnClickListener(v -> showCatalog(true));

        modelDotView = new View(this);
        LinearLayout.LayoutParams dotLp = new LinearLayout.LayoutParams(dp(8), dp(8));
        dotLp.rightMargin = dp(6);
        modelDotView.setLayoutParams(dotLp);

        modelPillLabel = new TextView(this);
        modelPillLabel.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11.5f);
        modelPillLabel.setTypeface(Typeface.DEFAULT_BOLD);
        modelPillLabel.setMaxLines(1);
        modelPillLabel.setEllipsize(TextUtils.TruncateAt.END);

        modelPill.addView(modelDotView);
        modelPill.addView(modelPillLabel);

        topBar.addView(titleCol);
        topBar.addView(proTopPill);
        topBar.addView(modelPill);
        homeShell.addView(topBar);

        ScrollView homeScroll = new ScrollView(this);
        homeScroll.setFillViewport(true);
        homeScroll.setVerticalScrollBarEnabled(false);

        ocrPageBox = new LinearLayout(this);
        ocrPageBox.setOrientation(LinearLayout.VERTICAL);
        homeScroll.addView(ocrPageBox);
        homeShell.addView(homeScroll, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        // ---------------- CATALOG, PRO & FULL PREVIEW SHELLS ----------------
        catalogShell = buildCatalogShell();
        catalogShell.setVisibility(View.GONE);
        proShell = buildProPaywallShell();
        proShell.setVisibility(View.GONE);
        previewFullShell = buildPreviewFullShell();
        previewFullShell.setVisibility(View.GONE);
        cropShell = buildCropShell();
        cropShell.setVisibility(View.GONE);

        rootFrame.addView(homeShell);
        rootFrame.addView(catalogShell);
        rootFrame.addView(proShell);
        rootFrame.addView(previewFullShell);
        rootFrame.addView(cropShell);

        refreshAll();
    }

    private void showCatalog(boolean show) {
        homeShell.setVisibility(show ? View.GONE : View.VISIBLE);
        catalogShell.setVisibility(show ? View.VISIBLE : View.GONE);
        if (proShell != null) proShell.setVisibility(View.GONE);
        if (previewFullShell != null) previewFullShell.setVisibility(View.GONE);
        if (cropShell != null) cropShell.setVisibility(View.GONE);
        refreshAll();
    }

    private void showProPaywall(boolean show, String reason) {
        pendingProReason = (reason != null) ? reason : "";
        if (proShell == null) return;
        homeShell.setVisibility(show ? View.GONE : View.VISIBLE);
        if (catalogShell != null) catalogShell.setVisibility(View.GONE);
        if (previewFullShell != null) previewFullShell.setVisibility(View.GONE);
        if (cropShell != null) cropShell.setVisibility(View.GONE);
        proShell.setVisibility(show ? View.VISIBLE : View.GONE);
        refreshAll();
    }

    private void showFullPreview(boolean show) {
        if (previewFullShell == null) return;
        homeShell.setVisibility(show ? View.GONE : View.VISIBLE);
        if (catalogShell != null) catalogShell.setVisibility(View.GONE);
        if (proShell != null) proShell.setVisibility(View.GONE);
        if (cropShell != null) cropShell.setVisibility(View.GONE);
        previewFullShell.setVisibility(show ? View.VISIBLE : View.GONE);
        if (show) {
            refreshFullPreviewContent();
        } else {
            refreshAll();
        }
    }

    private void showCropOverlay(boolean show) {
        if (cropShell == null) return;
        homeShell.setVisibility(show ? View.GONE : View.VISIBLE);
        if (catalogShell != null) catalogShell.setVisibility(View.GONE);
        if (proShell != null) proShell.setVisibility(View.GONE);
        if (previewFullShell != null) previewFullShell.setVisibility(View.GONE);
        cropShell.setVisibility(show ? View.VISIBLE : View.GONE);
        if (!show) {
            if (cropOverlayBmp != null && !cropOverlayBmp.isRecycled()) {
                cropOverlayBmp.recycle();
                cropOverlayBmp = null;
            }
            refreshAll();
        }
    }

    private void refreshFullPreviewContent() {
        if (previewFullActionRow != null) {
            populateActionIcons(previewFullActionRow, false, true);
        }
        if (previewFullWeb != null) {
            previewFullWeb.getSettings().setLoadWithOverviewMode(true);
            previewFullWeb.getSettings().setUseWideViewPort(true);
            previewFullWeb.setInitialScale(0);
            previewFullWeb.scrollTo(0, 0);
            String html = DocumentPreviewHtmlBuilder.buildA4Html(getActiveScanMarkdown());
            previewFullWeb.loadDataWithBaseURL("about:blank", html, "text/html", "UTF-8", null);
        }
    }

    private void refreshAll() {
        updateModelPill();
        refreshOcrPage();
        refreshCatalogPage();
        refreshProPage();
    }

    private void updateModelPill() {
        boolean isPro = (proManager != null && proManager.isPro());
        if (proTopPill != null) {
            if (isPro) {
                proTopPill.setBackground(pillBg(0xFFECFDF5, 0xFFA7F3D0, 20));
                proTopIcon.setColorFilter(ACCENT_EMERALD_DARK);
                proTopLabel.setTextColor(ACCENT_EMERALD_DARK);
                proTopLabel.setText("Pro ✓");
            } else {
                proTopPill.setBackground(pillBg(0xFFFFFBEB, 0xFFF59E0B, 20));
                proTopIcon.setColorFilter(ACCENT_AMBER);
                proTopLabel.setTextColor(ACCENT_AMBER);
                proTopLabel.setText("Pro " + ProEntitlementManager.PRICE_DISPLAY);
            }
        }
        boolean ready = (loadedKind != null);
        if (modelLoading) {
            modelPill.setBackground(pillBg(0xFFFFFBEB, 0xFFFDE68A, 20));
            modelDotView.setBackground(pillBg(ACCENT_AMBER, 0, 4));
            modelPillLabel.setTextColor(ACCENT_AMBER);
            modelPillLabel.setText("กำลังโหลด...");
        } else if (ready) {
            modelPill.setBackground(pillBg(0xFFECFDF5, 0xFFA7F3D0, 20));
            modelDotView.setBackground(pillBg(ACCENT_EMERALD_DARK, 0, 4));
            modelPillLabel.setTextColor(ACCENT_EMERALD_DARK);
            modelPillLabel.setText((layoutReady && tableReady && nlpReady) ? "พร้อมใช้ · AI+" : ((layoutReady && nlpReady) ? "พร้อมใช้ · AI" : "พร้อมใช้"));
        } else {
            modelPill.setBackground(pillBg(0xFFFFFBEB, 0xFFFDE68A, 20));
            modelDotView.setBackground(pillBg(ACCENT_AMBER, 0, 4));
            modelPillLabel.setTextColor(ACCENT_AMBER);
            modelPillLabel.setText("ยังไม่ได้โหลด");
        }
    }

    // Matches qtensor-engine's refreshOcrPage() clean LiquidGlass architecture
    private void refreshOcrPage() {
        if (ocrPageBox == null) return;
        ocrPageBox.removeAllViews();
        ocrPageBox.setOrientation(LinearLayout.VERTICAL);
        ocrPageBox.setGravity(Gravity.CENTER_HORIZONTAL);
        int wPx = getResources().getDisplayMetrics().widthPixels;
        int sidePad = wPx > dp(560) ? Math.max(dp(16), (wPx - dp(500)) / 2) : dp(16);
        ocrPageBox.setPadding(sidePad, dp(10), sidePad, dp(32));

        // 0) Minimal 2-Tab Segmented Switcher (สแกน OCR | เครื่องมือ)
        LinearLayout tabTrack = new LinearLayout(this);
        tabTrack.setOrientation(LinearLayout.HORIZONTAL);
        tabTrack.setBackground(LiquidGlass.segmentedTrack(this, 14, true));
        tabTrack.setPadding(dp(4), dp(4), dp(4), dp(4));
        LinearLayout.LayoutParams ttLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        ttLp.bottomMargin = dp(12);
        tabTrack.setLayoutParams(ttLp);

        String[] mainTabLabels = new String[]{"สแกน OCR", "เครื่องมือ", "ส่วนตัว"};
        for (int ti = 0; ti < mainTabLabels.length; ti++) {
            final int targetTab = ti;
            boolean sel = (mainTabIndex == ti);
            TextView tabTv = new TextView(this);
            tabTv.setText(mainTabLabels[ti]);
            tabTv.setGravity(Gravity.CENTER);
            tabTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13f);
            tabTv.setTypeface(sel ? Typeface.DEFAULT_BOLD : Typeface.DEFAULT);
            tabTv.setTextColor(sel ? TEXT_PRIMARY : (ti == 2 ? 0xFF4F46E5 : TEXT_SECONDARY));
            if (sel) tabTv.setBackground(LiquidGlass.segmentedThumb(this, 11, true));
            tabTv.setPadding(dp(6), dp(9), dp(6), dp(9));
            tabTv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
            tabTv.setOnClickListener(v -> {
                if (isOcrRunning) return;
                if (targetTab == 2) {
                    openRecentDocsTool();
                    return;
                }
                if (mainTabIndex == targetTab) return;
                mainTabIndex = targetTab;
                refreshOcrPage();
            });
            tabTrack.addView(tabTv);
        }
        ocrPageBox.addView(tabTrack);

        if (mainTabIndex == 1) {
            renderToolsTab();
            return;
        }

        boolean hasResultOrRun = isOcrRunning || !rawScanMarkdown.trim().isEmpty();

        // 1) Centered Hero
        LinearLayout heroWrap = new LinearLayout(this);
        heroWrap.setOrientation(LinearLayout.VERTICAL);
        heroWrap.setGravity(Gravity.CENTER_HORIZONTAL);
        LinearLayout.LayoutParams hwLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        hwLp.topMargin = hasResultOrRun ? dp(2) : dp(10);
        hwLp.bottomMargin = dp(18);
        heroWrap.setLayoutParams(hwLp);

        FrameLayout heroIcon = LiquidGlass.iconWell(this, R.drawable.ic_lg_ocr, 54, 27, ACCENT_EMERALD, true);
        LinearLayout.LayoutParams hiLp = new LinearLayout.LayoutParams(dp(54), dp(54));
        hiLp.bottomMargin = dp(12);
        heroIcon.setLayoutParams(hiLp);
        heroWrap.addView(heroIcon);

        TextView hTitle = new TextView(this);
        hTitle.setText("สแกนเอกสาร OCR");
        hTitle.setTextColor(TEXT_PRIMARY);
        hTitle.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 20f);
        hTitle.setTypeface(Typeface.create("sans-serif-medium", Typeface.BOLD));
        hTitle.setGravity(Gravity.CENTER);
        heroWrap.addView(hTitle);

        TextView hSub = new TextView(this);
        hSub.setText("สแกนรูปภาพ กล้อง หรือ PDF เป็นข้อความ & ตารางอัตโนมัติ (OpenThai 2.2)");
        hSub.setTextColor(TEXT_SECONDARY);
        hSub.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13f);
        hSub.setGravity(Gravity.CENTER);
        hSub.setPadding(dp(12), dp(4), dp(12), 0);
        heroWrap.addView(hSub);
        ocrPageBox.addView(heroWrap);

        // 2) Centered 2-Column Glass Action Cards (Pick File/Image · Camera)
        LinearLayout actionCardsRow = new LinearLayout(this);
        actionCardsRow.setOrientation(LinearLayout.HORIZONTAL);
        actionCardsRow.setClipChildren(false);
        actionCardsRow.setClipToPadding(false);
        LinearLayout.LayoutParams acrLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        acrLp.bottomMargin = dp(12);
        actionCardsRow.setLayoutParams(acrLp);

        actionCardsRow.addView(makeStarterCard(
                R.drawable.ic_lg_file,
                "เลือกไฟล์ / รูปภาพ",
                "JPG · PNG · PDF",
                ACCENT_BLUE,
                this::pickFileOrImage));
        View gap = new View(this);
        gap.setLayoutParams(new LinearLayout.LayoutParams(dp(10), 1));
        actionCardsRow.addView(gap);
        actionCardsRow.addView(makeStarterCard(
                R.drawable.ic_lg_camera,
                "ถ่ายภาพ",
                "กล้องเอกสาร",
                ACCENT_EMERALD,
                this::startCamera));
        ocrPageBox.addView(actionCardsRow);

        // 4) Compact Document Preview & Multi-page PDF Selector
        if (currentInputFile != null && previewThumbBmp != null && !previewThumbBmp.isRecycled()) {
            LinearLayout pvCard = makeCardBox();
            ImageView pv = new ImageView(this);
            pv.setImageBitmap(previewThumbBmp);
            pv.setAdjustViewBounds(true);
            pv.setScaleType(ImageView.ScaleType.FIT_CENTER);
            pv.setLayoutParams(new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(190)));
            pvCard.addView(pv);

            TextView pvCap = new TextView(this);
            pvCap.setText(isPdf
                    ? String.format(Locale.US, "%s · PDF (%d หน้า)", currentDisplayName, pdfPageCount)
                    : String.format(Locale.US, "%s · %dx%d px", currentDisplayName, previewImgW, previewImgH));
            pvCap.setTextColor(TEXT_SECONDARY);
            pvCap.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11.5f);
            pvCap.setGravity(Gravity.CENTER);
            pvCap.setPadding(0, dp(6), 0, 0);
            pvCard.addView(pvCap);

            if (!isPdf) {
                Button cropBtn = makeSmallPill("✂️ ครอบตัด / ดัดมุมกระดาษ", 0xFFEFF6FF, ACCENT_BLUE);
                cropBtn.setEnabled(!isOcrRunning);
                LinearLayout.LayoutParams cbLp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                cbLp.gravity = Gravity.CENTER_HORIZONTAL;
                cbLp.topMargin = dp(8);
                cropBtn.setLayoutParams(cbLp);
                cropBtn.setOnClickListener(v -> {
                    if (!isOcrRunning) openCropOverlay();
                });
                pvCard.addView(cropBtn);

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
                    boolean sel = (ocrImageFilterMode == fIdx);
                    TextView ftv = new TextView(this);
                    ftv.setText(fLabels[fIdx]);
                    ftv.setGravity(Gravity.CENTER);
                    ftv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
                    ftv.setTypeface(sel ? Typeface.DEFAULT_BOLD : Typeface.DEFAULT);
                    ftv.setTextColor(sel ? TEXT_PRIMARY : TEXT_SECONDARY);
                    if (sel) ftv.setBackground(LiquidGlass.segmentedThumb(this, 9, true));
                    ftv.setPadding(dp(6), dp(7), dp(6), dp(7));
                    ftv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
                    ftv.setOnClickListener(v -> {
                        if (!isOcrRunning && ocrImageFilterMode != targetF) {
                            applyOcrImageFilter(targetF);
                        }
                    });
                    fltTrack.addView(ftv);
                }
                pvCard.addView(fltTrack);
            }

            if (isPdf && pdfPageCount > 1) {
                LinearLayout navRow = new LinearLayout(this);
                navRow.setOrientation(LinearLayout.HORIZONTAL);
                navRow.setGravity(Gravity.CENTER);
                navRow.setPadding(0, dp(10), 0, 0);

                Button prevBtn = makeSmallPill("← ก่อนหน้า", BG_SURFACE,
                        pdfPreviewIndex > 0 ? TEXT_PRIMARY : TEXT_SECONDARY);
                prevBtn.setEnabled(!isOcrRunning && pdfPreviewIndex > 0);
                prevBtn.setOnClickListener(v -> {
                    if (!isOcrRunning && pdfPreviewIndex > 0) {
                        pdfPreviewIndex--;
                        if (selectedPdfPages.size() <= 1) {
                            selectedPdfPages.clear();
                            selectedPdfPages.add(pdfPreviewIndex + 1);
                        }
                        reloadPdfPreviewPage();
                    }
                });

                TextView pageTv = new TextView(this);
                pageTv.setText(String.format(Locale.US, "หน้า %d / %d", pdfPreviewIndex + 1, pdfPageCount));
                pageTv.setTextColor(TEXT_PRIMARY);
                pageTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
                pageTv.setTypeface(Typeface.DEFAULT_BOLD);
                pageTv.setPadding(dp(12), 0, dp(12), 0);

                Button nextBtn = makeSmallPill("ถัดไป →", BG_SURFACE,
                        pdfPreviewIndex + 1 < pdfPageCount ? TEXT_PRIMARY : TEXT_SECONDARY);
                nextBtn.setEnabled(!isOcrRunning && pdfPreviewIndex + 1 < pdfPageCount);
                nextBtn.setOnClickListener(v -> {
                    if (!isOcrRunning && pdfPreviewIndex + 1 < pdfPageCount) {
                        pdfPreviewIndex++;
                        if (selectedPdfPages.size() <= 1) {
                            selectedPdfPages.clear();
                            selectedPdfPages.add(pdfPreviewIndex + 1);
                        }
                        reloadPdfPreviewPage();
                    }
                });

                navRow.addView(prevBtn);
                navRow.addView(pageTv);
                navRow.addView(nextBtn);
                pvCard.addView(navRow);

                final boolean isProUser = (proManager != null && proManager.isPro());
                CheckBox scanAllCb = new CheckBox(this);
                boolean allSelected = isProUser && (selectedPdfPages.size() == pdfPageCount);
                scanAllCb.setText(isProUser
                        ? String.format(Locale.US, "สแกนทุกหน้า (%d/%d หน้า)",
                                selectedPdfPages.size(), pdfPageCount)
                        : "🔒 สแกนทุกหน้าพร้อมกัน (Pro " + ProEntitlementManager.PRICE_DISPLAY + ")");
                scanAllCb.setChecked(allSelected);
                scanAllCb.setEnabled(!isOcrRunning);
                scanAllCb.setTextColor(isProUser ? TEXT_PRIMARY : ACCENT_AMBER);
                scanAllCb.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
                scanAllCb.setButtonTintList(ColorStateList.valueOf(isProUser ? ACCENT_EMERALD : ACCENT_AMBER));
                LinearLayout.LayoutParams cbLp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                cbLp.gravity = Gravity.CENTER_HORIZONTAL;
                cbLp.topMargin = dp(6);
                scanAllCb.setLayoutParams(cbLp);
                scanAllCb.setOnClickListener(v -> {
                    if (isOcrRunning) return;
                    if (!isProUser) {
                        scanAllCb.setChecked(false);
                        showProPaywall(true, "แปลง PDF ทุกหน้าพร้อมกัน");
                        return;
                    }
                    selectedPdfPages.clear();
                    if (scanAllCb.isChecked()) {
                        for (int p = 1; p <= pdfPageCount; p++) selectedPdfPages.add(p);
                    } else {
                        selectedPdfPages.add(pdfPreviewIndex + 1);
                    }
                    refreshOcrPage();
                });
                pvCard.addView(scanAllCb);

                // Page chips row for selective scanning (Free: 1 page at a time; Pro: multi-page)
                HorizontalScrollView chipsScroll = new HorizontalScrollView(this);
                chipsScroll.setHorizontalScrollBarEnabled(false);
                LinearLayout.LayoutParams csLp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                csLp.topMargin = dp(8);
                chipsScroll.setLayoutParams(csLp);

                LinearLayout chipsRow = new LinearLayout(this);
                chipsRow.setOrientation(LinearLayout.HORIZONTAL);
                for (int p = 1; p <= pdfPageCount; p++) {
                    final int pageNum = p;
                    boolean sel = selectedPdfPages.contains(pageNum);
                    TextView chip = new TextView(this);
                    chip.setText("หน้า " + pageNum);
                    chip.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11.5f);
                    chip.setTypeface(Typeface.DEFAULT_BOLD);
                    chip.setTextColor(sel ? Color.WHITE : TEXT_PRIMARY);
                    chip.setBackground(pillBg(sel ? ACCENT_EMERALD : BG_SURFACE,
                            sel ? ACCENT_EMERALD : BORDER_SUBTLE, 10));
                    chip.setPadding(dp(11), dp(6), dp(11), dp(6));
                    LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                            LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                    clp.rightMargin = dp(6);
                    chip.setLayoutParams(clp);
                    chip.setOnClickListener(v -> {
                        if (isOcrRunning) return;
                        if (!isProUser) {
                            selectedPdfPages.clear();
                            selectedPdfPages.add(pageNum);
                            pdfPreviewIndex = pageNum - 1;
                            reloadPdfPreviewPage();
                            return;
                        }
                        if (selectedPdfPages.contains(pageNum)) {
                            if (selectedPdfPages.size() > 1) selectedPdfPages.remove(pageNum);
                            else Toast.makeText(this, "ต้องเลือกอย่างน้อย 1 หน้า", Toast.LENGTH_SHORT).show();
                        } else {
                            selectedPdfPages.add(pageNum);
                        }
                        refreshOcrPage();
                    });
                    chipsRow.addView(chip);
                }
                chipsScroll.addView(chipsRow);
                pvCard.addView(chipsScroll);
            }
            ocrPageBox.addView(pvCard);
        }

        // 5) Unified Scan Control Card (Speed Switcher + Primary Action Pill)
        LinearLayout scanControlCard = makeCardBox();
        scanControlCard.setPadding(dp(10), dp(10), dp(10), dp(10));
        LinearLayout.LayoutParams sccLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        sccLp.bottomMargin = dp(12);
        scanControlCard.setLayoutParams(sccLp);

        LinearLayout seg = new LinearLayout(this);
        seg.setOrientation(LinearLayout.HORIZONTAL);
        seg.setBackground(LiquidGlass.segmentedTrack(this, 13, true));
        seg.setPadding(dp(4), dp(4), dp(4), dp(4));
        LinearLayout.LayoutParams segLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        segLp.bottomMargin = dp(10);
        seg.setLayoutParams(segLp);

        boolean[] optVals = new boolean[]{false, true};
        String[] optLabels = new String[]{"⚡ เร็ว · แนะนำ", "🎯 ละเอียด"};
        for (int i = 0; i < optVals.length; i++) {
            final boolean wantDetailed = optVals[i];
            boolean sel = (detailedMode == wantDetailed);
            TextView tv = new TextView(this);
            tv.setText(optLabels[i]);
            tv.setGravity(Gravity.CENTER);
            tv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
            tv.setTypeface(sel ? Typeface.DEFAULT_BOLD : Typeface.DEFAULT);
            tv.setTextColor(sel ? TEXT_PRIMARY : TEXT_SECONDARY);
            if (sel) tv.setBackground(LiquidGlass.segmentedThumb(this, 10, true));
            tv.setPadding(dp(8), dp(9), dp(8), dp(9));
            tv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
            tv.setOnClickListener(v -> {
                if (isOcrRunning) return;
                detailedMode = wantDetailed;
                refreshOcrPage();
            });
            seg.addView(tv);
        }
        scanControlCard.addView(seg);

        Button scanBtn = new Button(this);
        scanBtn.setAllCaps(false);
        String scanLabel = isOcrRunning ? "หยุดสแกน" : "เริ่มสแกน";
        if (!isOcrRunning && isPdf && pdfPageCount > 1) {
            if (selectedPdfPages.size() == 1) {
                int focusedPage = selectedPdfPages.iterator().next();
                scanLabel = String.format(Locale.US, "เริ่มสแกน (หน้า %d)", focusedPage);
            } else if (selectedPdfPages.size() > 1) {
                scanLabel = String.format(Locale.US, "เริ่มสแกน (%d หน้า)", selectedPdfPages.size());
            }
        }
        scanBtn.setText(scanLabel);
        scanBtn.setTextColor(Color.WHITE);
        scanBtn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14f);
        scanBtn.setTypeface(Typeface.DEFAULT_BOLD);
        scanBtn.setBackground(LiquidGlass.solidPill(this, 14, isOcrRunning ? ACCENT_RED : ACCENT_EMERALD));
        LiquidGlass.elevate(scanBtn, 3, isOcrRunning ? ACCENT_RED : ACCENT_EMERALD, true);
        scanBtn.setLayoutParams(new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(46)));
        scanBtn.setOnClickListener(v -> {
            if (isOcrRunning) {
                cancelRequested = true;
                ocrStatusText = "กำลังหยุด...";
                if (ocrPhaseTv != null) ocrPhaseTv.setText(ocrStatusText);
                if (nativeHandle != 0L) QTensorOcrNative.nativeCancel(nativeHandle);
            } else {
                onScanClicked();
            }
        });
        scanControlCard.addView(scanBtn);
        ocrPageBox.addView(scanControlCard);

        // 6) Live Telemetry & Progress Card
        if (isOcrRunning || !ocrStatusText.isEmpty() || !ocrLiveSpeedText.isEmpty()) {
            LinearLayout progCard = makeCardBox();
            progCard.setPadding(dp(14), dp(12), dp(14), dp(12));

            LinearLayout metaRow = new LinearLayout(this);
            metaRow.setOrientation(LinearLayout.HORIZONTAL);
            metaRow.setGravity(Gravity.CENTER_VERTICAL);

            ocrPhaseTv = new TextView(this);
            ocrPhaseTv.setText(ocrStatusText);
            ocrPhaseTv.setTextColor(TEXT_PRIMARY);
            ocrPhaseTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
            ocrPhaseTv.setTypeface(Typeface.DEFAULT_BOLD);
            ocrPhaseTv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

            ocrSpeedTv = new TextView(this);
            ocrSpeedTv.setText(ocrLiveSpeedText);
            ocrSpeedTv.setTextColor(ACCENT_EMERALD);
            ocrSpeedTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11.5f);
            ocrSpeedTv.setTypeface(Typeface.DEFAULT_BOLD);
            ocrSpeedTv.setPadding(dp(8), 0, 0, 0);

            metaRow.addView(ocrPhaseTv);
            metaRow.addView(ocrSpeedTv);
            progCard.addView(metaRow);

            ocrProgressBar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
            ocrProgressBar.setMax(100);
            ocrProgressBar.setProgress(Math.max(0, Math.min(100, ocrProgressPct)));
            ocrProgressBar.setProgressTintList(ColorStateList.valueOf(ACCENT_EMERALD));
            ocrProgressBar.setProgressBackgroundTintList(ColorStateList.valueOf(0xFFE2E8F0));
            LinearLayout.LayoutParams pbLp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(6));
            pbLp.topMargin = dp(8);
            ocrProgressBar.setLayoutParams(pbLp);
            ocrProgressBar.setVisibility(isOcrRunning ? View.VISIBLE : View.GONE);
            progCard.addView(ocrProgressBar);

            ocrPageBox.addView(progCard);
        } else {
            ocrProgressBar = null;
            ocrPhaseTv = null;
            ocrSpeedTv = null;
        }

        // 6.5) Smart Entity Summary Card (OpenThai NLP Core)
        if (hasResultOrRun && !isOcrRunning
                && (isNlpRunning || !nlpEntities.isEmpty() || !nlpStatusMsg.isEmpty())) {
            LinearLayout entCard = makeCardBox();
            LinearLayout entHdr = new LinearLayout(this);
            entHdr.setOrientation(LinearLayout.HORIZONTAL);
            entHdr.setGravity(Gravity.CENTER_VERTICAL);
            final boolean showChips = nlpCardExpanded && !nlpEntities.isEmpty();
            entHdr.setPadding(0, 0, 0, (showChips || (nlpEntities.isEmpty() && (!nlpStatusMsg.isEmpty() || isNlpRunning))) ? dp(8) : 0);

            TextView entTitle = new TextView(this);
            entTitle.setText("สรุปข้อมูลสำคัญ · OpenThai NLP");
            entTitle.setTextColor(TEXT_PRIMARY);
            entTitle.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13f);
            entTitle.setTypeface(Typeface.DEFAULT_BOLD);
            entTitle.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

            TextView entHint = new TextView(this);
            if (!nlpEntities.isEmpty()) {
                entHint.setText(nlpCardExpanded
                        ? "แตะเพื่อคัดลอก · ย่อ ▲"
                        : ("พบ " + nlpEntities.size() + " รายการ · แตะขยาย ▼"));
            } else {
                entHint.setText("");
            }
            entHint.setTextColor(nlpEntities.isEmpty() ? TEXT_SECONDARY : ACCENT_BLUE);
            entHint.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11.5f);
            if (!nlpEntities.isEmpty()) {
                entHint.setTypeface(Typeface.DEFAULT_BOLD);
                entHdr.setClickable(true);
                entHdr.setOnClickListener(v -> {
                    nlpCardExpanded = !nlpCardExpanded;
                    refreshOcrPage();
                });
            }

            entHdr.addView(entTitle);
            entHdr.addView(entHint);
            entCard.addView(entHdr);

            if (!nlpEntities.isEmpty()) {
                if (nlpCardExpanded) {
                    int maxRowDp = Math.max(240, (int) (getResources().getDisplayMetrics().widthPixels
                            / getResources().getDisplayMetrics().density) - 64);
                    LinearLayout curRow = new LinearLayout(this);
                    curRow.setOrientation(LinearLayout.HORIZONTAL);
                    LinearLayout.LayoutParams rlp = new LinearLayout.LayoutParams(
                            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                    rlp.bottomMargin = dp(6);
                    curRow.setLayoutParams(rlp);
                    int usedDp = 0;

                    for (NlpEntityItem item : nlpEntities) {
                        String thaiLbl = thaiEntityLabel(item.label);
                        int accent = entityAccentColor(item.label);
                        String chipText = thaiLbl + ": " + item.text;
                        int estDp = Math.min(maxRowDp, 28 + chipText.length() * 8);
                        if (usedDp > 0 && usedDp + estDp > maxRowDp) {
                            entCard.addView(curRow);
                            curRow = new LinearLayout(this);
                            curRow.setOrientation(LinearLayout.HORIZONTAL);
                            LinearLayout.LayoutParams nextLp = new LinearLayout.LayoutParams(
                                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                            nextLp.bottomMargin = dp(6);
                            curRow.setLayoutParams(nextLp);
                            usedDp = 0;
                        }

                        TextView chip = new TextView(this);
                        chip.setText(chipText);
                        chip.setTextColor(accent);
                        chip.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11.5f);
                        chip.setTypeface(Typeface.DEFAULT_BOLD);
                        chip.setPadding(dp(10), dp(5), dp(10), dp(5));
                        chip.setSingleLine(true);
                        chip.setEllipsize(TextUtils.TruncateAt.END);
                        chip.setMaxWidth(dp(maxRowDp - 8));
                        chip.setBackground(LiquidGlass.surface(this, 10, true, accent, true));
                        LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                        clp.rightMargin = dp(6);
                        chip.setLayoutParams(clp);
                        chip.setClickable(true);
                        chip.setOnClickListener(v -> copyPlainSnippet(item.text));
                        curRow.addView(chip);
                        usedDp += estDp;
                    }
                    if (curRow.getChildCount() > 0) {
                        entCard.addView(curRow);
                    }
                }
            } else {
                TextView statusTv = new TextView(this);
                statusTv.setText(nlpStatusMsg.isEmpty() ? "กำลังวิเคราะห์..." : nlpStatusMsg);
                statusTv.setTextColor(TEXT_SECONDARY);
                statusTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
                entCard.addView(statusTv);
            }
            ocrPageBox.addView(entCard);
        }

        // 7) Full-Page A4 Fit-to-Screen Zoomable Preview Card + Top Vector-Icon Toolbar
        if (hasResultOrRun) {
            LinearLayout outCard = makeCardBox();
            if (!isOcrRunning && !rawScanMarkdown.trim().isEmpty()) {
                LinearLayout topActionRow = new LinearLayout(this);
                topActionRow.setOrientation(LinearLayout.HORIZONTAL);
                topActionRow.setGravity(Gravity.CENTER_VERTICAL);
                topActionRow.setPadding(0, 0, 0, dp(10));

                TextView resHdrTv = new TextView(this);
                resHdrTv.setText("ตัวอย่างหน้าเอกสาร");
                resHdrTv.setTextColor(TEXT_PRIMARY);
                resHdrTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13.5f);
                resHdrTv.setTypeface(Typeface.DEFAULT_BOLD);
                resHdrTv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
                topActionRow.addView(resHdrTv);

                populateActionIcons(topActionRow, true, false);
                outCard.addView(topActionRow);

                View sep = new View(this);
                sep.setBackgroundColor(BORDER_SUBTLE);
                LinearLayout.LayoutParams sepLp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT, Math.max(1, dp(1)));
                sepLp.bottomMargin = dp(10);
                sep.setLayoutParams(sepLp);
                outCard.addView(sep);

                FrameLayout webFrame = new FrameLayout(this);
                webFrame.setBackground(pillBg(0xFFE2E8F0, BORDER_SUBTLE, 12));
                webFrame.setPadding(dp(2), dp(2), dp(2), dp(2));
                webFrame.setClipToPadding(true);

                int previewH = Math.max(dp(380), Math.min(dp(540),
                        Math.round(getResources().getDisplayMetrics().heightPixels * 0.56f)));
                ZoomableDocWebView web = new ZoomableDocWebView(this);
                String html = DocumentPreviewHtmlBuilder.buildA4Html(getActiveScanMarkdown());
                web.loadDataWithBaseURL("about:blank", html, "text/html", "UTF-8", null);
                webFrame.addView(web, new FrameLayout.LayoutParams(
                        FrameLayout.LayoutParams.MATCH_PARENT, previewH));
                outCard.addView(webFrame);

                TextView zoomHintTv = new TextView(this);
                zoomHintTv.setText("บีบนิ้วเพื่อซูมดูรายละเอียด • แตะปุ่ม ⤢ เพื่อเปิดเต็มหน้าจอ");
                zoomHintTv.setTextColor(TEXT_SECONDARY);
                zoomHintTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11f);
                zoomHintTv.setGravity(Gravity.CENTER);
                zoomHintTv.setPadding(0, dp(8), 0, 0);
                outCard.addView(zoomHintTv);

                ocrResultBox = null;
            } else {
                ocrResultBox = new LinearLayout(this);
                ocrResultBox.setOrientation(LinearLayout.VERTICAL);
                ocrResultBox.setPadding(0, dp(2), 0, dp(4));
                String activeMd = getActiveScanMarkdown();
                String displayOcr = (activeMd.trim().isEmpty() && isOcrRunning)
                        ? "กำลังวิเคราะห์เลย์เอาต์เอกสาร..."
                        : activeMd;
                MarkdownRenderer.renderAiMessage(this, ocrResultBox, displayOcr, isOcrRunning, true);
                outCard.addView(ocrResultBox);
            }
            ocrPageBox.addView(outCard);
        } else {
            ocrResultBox = null;
        }
    }

    private void renderToolsTab() {
        LinearLayout hdr = new LinearLayout(this);
        hdr.setOrientation(LinearLayout.VERTICAL);
        hdr.setGravity(Gravity.CENTER_HORIZONTAL);
        LinearLayout.LayoutParams hLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        hLp.topMargin = dp(8);
        hLp.bottomMargin = dp(18);
        hdr.setLayoutParams(hLp);

        TextView t = new TextView(this);
        t.setText("เครื่องมือเอกสาร");
        t.setTextColor(TEXT_PRIMARY);
        t.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 19f);
        t.setTypeface(Typeface.create("sans-serif-medium", Typeface.BOLD));
        t.setGravity(Gravity.CENTER);
        hdr.addView(t);

        TextView s = new TextView(this);
        s.setText("แปลงและจัดการไฟล์ PDF / Word ออฟไลน์ 100% บนเครื่อง");
        s.setTextColor(TEXT_SECONDARY);
        s.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
        s.setGravity(Gravity.CENTER);
        s.setPadding(dp(12), dp(4), dp(12), 0);
        hdr.addView(s);
        ocrPageBox.addView(hdr);

        int[][] iconRes = new int[][]{
                {R.drawable.ic_image, R.drawable.ic_lg_pdf_img},
                {R.drawable.ic_docx, R.drawable.ic_lg_file},
                {R.drawable.ic_lg_merge, R.drawable.ic_lg_split},
                {R.drawable.ic_lg_compress, R.drawable.ic_lg_organize},
                {R.drawable.ic_lg_sign, R.drawable.ic_lg_idcard},
                {R.drawable.ic_lg_redact, R.drawable.ic_shield_lock},
                {R.drawable.ic_lg_excel, 0}
        };
        String[][] titles = new String[][]{
                {"รูป → PDF", "PDF → รูปภาพ"},
                {"PDF → DOCX", "DOCX → PDF"},
                {"รวม PDF", "แยกหน้า PDF"},
                {"ย่อขนาด PDF", "จัดหน้า PDF"},
                {"เซ็น & ลายน้ำ", "สแกนบัตร 2 หน้า"},
                {"เบลอข้อมูล (PDPA)", "ตั้งรหัส PDF"},
                {"ตาราง → Excel", ""}
        };
        String[][] subs = new String[][]{
                {"รวมหลายรูป · จัดลำดับ", "ส่งออก JPG / PNG ลงคลังภาพ"},
                {"แปลงเป็น Word พร้อมตาราง", "แปลง Word เป็น PDF"},
                {"รวมหลายไฟล์เป็นไฟล์เดียว", "แยกเฉพาะหน้าที่ต้องการ"},
                {"ลดขนาดไฟล์สำหรับส่งงาน", "หมุน ลบ และสลับลำดับหน้า"},
                {"วาดลายเซ็น & รับรองสำเนา", "หน้า-หลังลง A4 อัตโนมัติ"},
                {"เลือกเบลอคำสำคัญ & วาดทับ", "ล็อกไฟล์ด้วยรหัสผ่าน"},
                {"ถอดตารางออกเป็นไฟล์ .xlsx", ""}
        };
        int[][] accents = new int[][]{
                {ACCENT_BLUE, 0xFF4F46E5},
                {ACCENT_EMERALD, 0xFF4F46E5},
                {ACCENT_BLUE, ACCENT_EMERALD},
                {ACCENT_AMBER, ACCENT_BLUE},
                {0xFF4F46E5, ACCENT_EMERALD},
                {ACCENT_RED, 0xFF4F46E5},
                {ACCENT_EMERALD, 0}
        };
        Runnable[][] acts = new Runnable[][]{
                {this::openImageToPdfTool, this::openPdfToImagesTool},
                {this::pickPdfForDocx, this::pickDocxForPdf},
                {() -> openPdfTools(0), () -> openPdfTools(1)},
                {() -> openPdfTools(2), this::openPdfOrganizeTool},
                {this::openPdfSignTool, this::openIdCardScanTool},
                {this::openPdpaRedactTool, this::openPdfProtectTool},
                {this::pickDocForExcel, null}
        };

        for (int r = 0; r < titles.length; r++) {
            LinearLayout row = new LinearLayout(this);
            row.setOrientation(LinearLayout.HORIZONTAL);
            row.setClipChildren(false);
            row.setClipToPadding(false);
            LinearLayout.LayoutParams rLp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            rLp.bottomMargin = dp(10);
            row.setLayoutParams(rLp);

            for (int c = 0; c < 2; c++) {
                if (acts[r][c] == null) {
                    View emptySlot = new View(this);
                    emptySlot.setLayoutParams(new LinearLayout.LayoutParams(0, 1, 1f));
                    row.addView(emptySlot);
                } else {
                    row.addView(makeStarterCard(iconRes[r][c], titles[r][c], subs[r][c], accents[r][c], acts[r][c]));
                }
                if (c == 0) {
                    View colGap = new View(this);
                    colGap.setLayoutParams(new LinearLayout.LayoutParams(dp(10), 1));
                    row.addView(colGap);
                }
            }
            ocrPageBox.addView(row);
        }
    }

    private LinearLayout makeStarterCard(int iconRes, String title, String subtitle, int accentColor, Runnable onTap) {
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setGravity(Gravity.CENTER_HORIZONTAL);
        card.setBackground(LiquidGlass.surface(this, 18, true, 0, true));
        LiquidGlass.elevate(card, 3, accentColor, true);
        card.setPadding(dp(10), dp(14), dp(10), dp(14));
        card.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        card.setClickable(true);
        card.setFocusable(true);
        card.setOnClickListener(v -> onTap.run());

        FrameLayout iw = LiquidGlass.iconWell(this, iconRes, 42, 21, accentColor, true);
        LinearLayout.LayoutParams iwLp = new LinearLayout.LayoutParams(dp(42), dp(42));
        iwLp.bottomMargin = dp(8);
        iw.setLayoutParams(iwLp);
        card.addView(iw);

        TextView t = new TextView(this);
        t.setText(title);
        t.setTextColor(TEXT_PRIMARY);
        t.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13f);
        t.setTypeface(Typeface.DEFAULT_BOLD);
        t.setGravity(Gravity.CENTER);
        card.addView(t);

        TextView s = new TextView(this);
        s.setText(subtitle);
        s.setTextColor(TEXT_SECONDARY);
        s.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11f);
        s.setGravity(Gravity.CENTER);
        s.setPadding(0, dp(2), 0, 0);
        card.addView(s);
        return card;
    }

    private LinearLayout makeCardBox() {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setBackground(LiquidGlass.surface(this, 18, true, 0, false));
        LiquidGlass.elevate(box, 2, 0, true);
        box.setPadding(dp(14), dp(14), dp(14), dp(14));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.bottomMargin = dp(12);
        box.setLayoutParams(lp);
        return box;
    }

    private Button makeSmallPill(String text, int bgColor, int fgColor) {
        Button b = new Button(this);
        b.setAllCaps(false);
        b.setText(text);
        b.setTextColor(fgColor);
        b.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
        b.setTypeface(Typeface.DEFAULT_BOLD);
        b.setBackground(LiquidGlass.solidPill(this, 12, bgColor));
        b.setPadding(dp(14), dp(6), dp(14), dp(6));
        b.setMinHeight(0);
        b.setMinimumHeight(0);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, dp(34));
        lp.rightMargin = dp(8);
        b.setLayoutParams(lp);
        return b;
    }

    private FrameLayout makeIconActionBtn(int iconRes, int bgColor, int strokeColor, int iconTint, Runnable onClick) {
        FrameLayout btn = new FrameLayout(this);
        btn.setBackground(pillBg(bgColor, strokeColor, 11));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(dp(36), dp(36));
        lp.leftMargin = dp(6);
        btn.setLayoutParams(lp);
        btn.setClickable(true);
        btn.setFocusable(true);
        btn.setOnClickListener(v -> onClick.run());

        ImageView iv = new ImageView(this);
        iv.setImageResource(iconRes);
        iv.setColorFilter(iconTint);
        FrameLayout.LayoutParams ilp = new FrameLayout.LayoutParams(dp(18), dp(18), Gravity.CENTER);
        iv.setLayoutParams(ilp);
        btn.addView(iv);
        return btn;
    }

    private void populateActionIcons(LinearLayout row, boolean includeFullscreenBtn, boolean insideFullPreview) {
        if (!includeFullscreenBtn) {
            row.removeAllViews();
        }
        final boolean isProUser = (proManager != null && proManager.isPro());

        // Save vector icon button (.txt free / .docx Pro)
        row.addView(makeIconActionBtn(
                R.drawable.ic_save, ACCENT_EMERALD, 0, Color.WHITE,
                this::showSaveMenu));

        // Copy vector icon button (Free)
        row.addView(makeIconActionBtn(
                R.drawable.ic_copy, BG_SURFACE, BORDER_SUBTLE, TEXT_PRIMARY,
                this::copyResult));

        // Share vector icon button (Pro ฿49)
        row.addView(makeIconActionBtn(
                R.drawable.ic_share,
                isProUser ? 0xFF4F46E5 : 0xFFFFFBEB,
                isProUser ? 0 : 0xFFF59E0B,
                isProUser ? Color.WHITE : ACCENT_AMBER,
                () -> {
                    if (!isProUser) {
                        showProPaywall(true, "แชร์ไฟล์ Word / ข้อความ ไปยัง LINE และแอปอื่น");
                    } else {
                        showShareMenu();
                    }
                }));

        // PDPA Mask vector icon toggle (Pro ฿49)
        if (!maskedScanMarkdown.isEmpty()) {
            final boolean maskOn = isProUser && pdpaMaskEnabled;
            row.addView(makeIconActionBtn(
                    R.drawable.ic_shield_lock,
                    maskOn ? 0xFFDC2626 : BG_SURFACE,
                    maskOn ? 0 : (isProUser ? 0xFFFCA5A5 : 0xFFF59E0B),
                    maskOn ? Color.WHITE : (isProUser ? 0xFFDC2626 : ACCENT_AMBER),
                    () -> {
                        if (!isProUser) {
                            showProPaywall(true, "ซ่อนข้อมูลส่วนบุคคล (PDPA) อัตโนมัติ");
                        } else {
                            pdpaMaskEnabled = !pdpaMaskEnabled;
                            if (insideFullPreview) {
                                refreshFullPreviewContent();
                            } else {
                                refreshOcrPage();
                            }
                        }
                    }));
        }

        // Fullscreen Zoom vector icon button
        if (includeFullscreenBtn) {
            row.addView(makeIconActionBtn(
                    R.drawable.ic_fullscreen, ACCENT_BLUE, 0, Color.WHITE,
                    () -> showFullPreview(true)));
        }
    }

    private LinearLayout buildPreviewFullShell() {
        LinearLayout wrap = new LinearLayout(this);
        wrap.setOrientation(LinearLayout.VERTICAL);

        LinearLayout top = new LinearLayout(this);
        top.setOrientation(LinearLayout.HORIZONTAL);
        top.setGravity(Gravity.CENTER_VERTICAL);
        top.setPadding(dp(12), dp(10), dp(12), dp(10));
        top.setBackgroundColor(Color.WHITE);

        TextView backBtn = new TextView(this);
        backBtn.setText("← กลับ");
        backBtn.setTextColor(ACCENT_BLUE);
        backBtn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14.5f);
        backBtn.setTypeface(Typeface.DEFAULT_BOLD);
        backBtn.setPadding(dp(4), dp(6), dp(10), dp(6));
        backBtn.setOnClickListener(v -> showFullPreview(false));

        TextView title = new TextView(this);
        title.setText("พรีวิวเต็มหน้า");
        title.setTextColor(TEXT_PRIMARY);
        title.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 15.5f);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        title.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        previewFullActionRow = new LinearLayout(this);
        previewFullActionRow.setOrientation(LinearLayout.HORIZONTAL);
        previewFullActionRow.setGravity(Gravity.CENTER_VERTICAL);

        top.addView(backBtn);
        top.addView(title);
        top.addView(previewFullActionRow);
        wrap.addView(top);

        View line = new View(this);
        line.setBackgroundColor(BORDER_SUBTLE);
        wrap.addView(line, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, Math.max(1, dp(1))));

        previewFullWeb = new ZoomableDocWebView(this);
        wrap.addView(previewFullWeb, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));
        return wrap;
    }

    private LinearLayout buildCropShell() {
        LinearLayout wrap = new LinearLayout(this);
        wrap.setOrientation(LinearLayout.VERTICAL);
        wrap.setBackgroundColor(0xFF0F172A);

        LinearLayout head = new LinearLayout(this);
        head.setOrientation(LinearLayout.HORIZONTAL);
        head.setGravity(Gravity.CENTER_VERTICAL);
        head.setPadding(dp(12), dp(10), dp(12), dp(10));
        head.setBackgroundColor(0xFF1E293B);

        TextView cancelBtn = new TextView(this);
        cancelBtn.setText("← ยกเลิก");
        cancelBtn.setTextColor(Color.WHITE);
        cancelBtn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14f);
        cancelBtn.setTypeface(Typeface.DEFAULT_BOLD);
        cancelBtn.setPadding(dp(6), dp(6), dp(12), dp(6));
        cancelBtn.setOnClickListener(v -> showCropOverlay(false));

        TextView title = new TextView(this);
        title.setText("ครอบตัด & ดัดมุม");
        title.setTextColor(Color.WHITE);
        title.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 15.5f);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        title.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        TextView fullBtn = new TextView(this);
        fullBtn.setText("เต็มภาพ");
        fullBtn.setTextColor(Color.WHITE);
        fullBtn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
        fullBtn.setBackground(pillBg(0xFF334155, 0, 10));
        fullBtn.setPadding(dp(10), dp(6), dp(10), dp(6));
        LinearLayout.LayoutParams flp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        flp.rightMargin = dp(6);
        fullBtn.setLayoutParams(flp);
        fullBtn.setOnClickListener(v -> {
            if (cropView != null) cropView.resetFullQuad();
        });

        TextView autoBtn = new TextView(this);
        autoBtn.setText("ออโต้");
        autoBtn.setTextColor(Color.WHITE);
        autoBtn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
        autoBtn.setTypeface(Typeface.DEFAULT_BOLD);
        autoBtn.setBackground(pillBg(ACCENT_BLUE, 0, 10));
        autoBtn.setPadding(dp(10), dp(6), dp(10), dp(6));
        autoBtn.setOnClickListener(v -> {
            if (cropView != null && cropOverlayBmp != null) {
                cropView.setQuad(DocumentCropView.autoDetectDocumentQuad(cropOverlayBmp));
            }
        });

        head.addView(cancelBtn);
        head.addView(title);
        head.addView(fullBtn);
        head.addView(autoBtn);
        wrap.addView(head);

        cropView = new DocumentCropView(this);
        wrap.addView(cropView, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        LinearLayout foot = new LinearLayout(this);
        foot.setOrientation(LinearLayout.HORIZONTAL);
        foot.setPadding(dp(16), dp(12), dp(16), dp(14));
        foot.setBackgroundColor(0xFF1E293B);

        TextView applyBtn = new TextView(this);
        applyBtn.setText("✓ ยืนยันครอบตัด & ดัดมุม");
        applyBtn.setGravity(Gravity.CENTER);
        applyBtn.setTextColor(Color.WHITE);
        applyBtn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 15f);
        applyBtn.setTypeface(Typeface.DEFAULT_BOLD);
        applyBtn.setBackground(LiquidGlass.solidPill(this, 14, ACCENT_EMERALD));
        applyBtn.setPadding(dp(16), dp(13), dp(16), dp(13));
        applyBtn.setLayoutParams(new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));
        applyBtn.setOnClickListener(v -> confirmCropAndDewarp());
        foot.addView(applyBtn);
        wrap.addView(foot);

        return wrap;
    }

    private static final class ZoomableDocWebView extends WebView {
        ZoomableDocWebView(Context ctx) {
            super(ctx);
            WebSettings ws = getSettings();
            ws.setJavaScriptEnabled(false);
            ws.setUseWideViewPort(true);
            ws.setLoadWithOverviewMode(true);
            ws.setSupportZoom(true);
            ws.setBuiltInZoomControls(true);
            ws.setDisplayZoomControls(false);
            ws.setDefaultTextEncodingName("UTF-8");
            setInitialScale(0);
            setBackgroundColor(0xFFE2E8F0);
            setWebViewClient(new WebViewClient());
        }

        @Override
        public boolean onTouchEvent(MotionEvent ev) {
            if (getParent() != null) {
                boolean zoomedOrPinch = (ev.getPointerCount() >= 2)
                        || canScrollHorizontally(-1)
                        || canScrollHorizontally(1);
                getParent().requestDisallowInterceptTouchEvent(zoomedOrPinch);
            }
            return super.onTouchEvent(ev);
        }
    }

    // ---------------- MODEL CATALOG VIEW ----------------
    private LinearLayout buildCatalogShell() {
        LinearLayout wrap = new LinearLayout(this);
        wrap.setOrientation(LinearLayout.VERTICAL);

        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        col.setPadding(dp(18), dp(14), dp(18), dp(24));

        LinearLayout head = new LinearLayout(this);
        head.setOrientation(LinearLayout.HORIZONTAL);
        head.setGravity(Gravity.CENTER_VERTICAL);
        head.setPadding(0, dp(4), 0, dp(16));

        TextView backBtn = new TextView(this);
        backBtn.setText("← กลับ");
        backBtn.setTextColor(ACCENT_BLUE);
        backBtn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 15f);
        backBtn.setTypeface(Typeface.DEFAULT_BOLD);
        backBtn.setPadding(dp(4), dp(6), dp(14), dp(6));
        backBtn.setOnClickListener(v -> showCatalog(false));

        TextView title = new TextView(this);
        title.setText("Model Catalog");
        title.setTextColor(TEXT_PRIMARY);
        title.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 20f);
        title.setTypeface(Typeface.create("sans-serif-medium", Typeface.BOLD));

        head.addView(backBtn);
        head.addView(title);
        col.addView(head);

        catProgress = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        catProgress.setIndeterminate(true);
        catProgress.setVisibility(View.GONE);
        col.addView(catProgress);

        catStatusText = new TextView(this);
        catStatusText.setTextColor(TEXT_SECONDARY);
        catStatusText.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
        catStatusText.setPadding(0, dp(4), 0, dp(10));
        catStatusText.setVisibility(View.GONE);
        col.addView(catStatusText);

        // Unified Card: OpenThai Dual-Core (OCR-Text 2.2 + Pixel Layout + OpenThai 2.0 NLP)
        LinearLayout c1 = makeCardBox();
        LinearLayout c1Top = new LinearLayout(this);
        c1Top.setOrientation(LinearLayout.HORIZONTAL);
        c1Top.setGravity(Gravity.CENTER_VERTICAL);

        FrameLayout c1Icon = LiquidGlass.iconWell(this, R.drawable.ic_lg_cpu, 38, 19, ACCENT_EMERALD, true);
        LinearLayout.LayoutParams i1Lp = new LinearLayout.LayoutParams(dp(38), dp(38));
        i1Lp.rightMargin = dp(10);
        c1Icon.setLayoutParams(i1Lp);
        c1Top.addView(c1Icon);

        TextView c1Title = new TextView(this);
        c1Title.setText("ชุดโมเดล OpenThai Quad-Core");
        c1Title.setTextColor(TEXT_PRIMARY);
        c1Title.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 15.5f);
        c1Title.setTypeface(Typeface.DEFAULT_BOLD);
        c1Title.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        catDualBadge = new TextView(this);
        catDualBadge.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11f);
        catDualBadge.setTypeface(Typeface.DEFAULT_BOLD);
        catDualBadge.setPadding(dp(10), dp(4), dp(10), dp(4));

        c1Top.addView(c1Title);
        c1Top.addView(catDualBadge);
        c1.addView(c1Top);

        TextView c1Desc = new TextView(this);
        c1Desc.setText("รวม 4 โมเดลพร้อมใช้ในแอป: อ่านไทย+อังกฤษ (~7.87 MB) + PP-DocLayout-M (~11.1 MB) + SLANet+ Table AI (~7.26 MB) + OpenThai 2.0 NLP (~29 MB) ทำงานออฟไลน์ 100%");
        c1Desc.setTextColor(TEXT_SECONDARY);
        c1Desc.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
        c1Desc.setPadding(0, dp(8), 0, dp(8));
        c1.addView(c1Desc);

        catDualFilesInfo = new TextView(this);
        catDualFilesInfo.setTextColor(TEXT_SECONDARY);
        catDualFilesInfo.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
        catDualFilesInfo.setPadding(0, 0, 0, dp(12));
        c1.addView(catDualFilesInfo);

        catDualBtn = new TextView(this);
        catDualBtn.setGravity(Gravity.CENTER);
        catDualBtn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13.5f);
        catDualBtn.setTypeface(Typeface.DEFAULT_BOLD);
        catDualBtn.setPadding(dp(14), dp(12), dp(14), dp(12));
        catDualBtn.setOnClickListener(v -> installAndLoadAllModels());
        c1.addView(catDualBtn);

        TextView licBtn = new TextView(this);
        licBtn.setText("Open Source Licenses (Apache 2.0)");
        licBtn.setGravity(Gravity.CENTER);
        licBtn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
        licBtn.setTextColor(ACCENT_BLUE);
        licBtn.setBackground(pillBg(0xFFEFF6FF, 0xFFBFDBFE, 10));
        licBtn.setPadding(dp(10), dp(8), dp(10), dp(8));
        LinearLayout.LayoutParams lbp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lbp.topMargin = dp(8);
        licBtn.setLayoutParams(lbp);
        licBtn.setOnClickListener(v -> showApacheLicenseDialog());
        c1.addView(licBtn);
        col.addView(c1);

        // Card 2: QTensor Native Engine technical details
        LinearLayout engCard = makeCardBox();
        LinearLayout engTop = new LinearLayout(this);
        engTop.setOrientation(LinearLayout.HORIZONTAL);
        engTop.setGravity(Gravity.CENTER_VERTICAL);

        FrameLayout engIcon = LiquidGlass.iconWell(this, R.drawable.ic_shield_lock, 38, 19, 0xFF4F46E5, true);
        LinearLayout.LayoutParams eiLp = new LinearLayout.LayoutParams(dp(38), dp(38));
        eiLp.rightMargin = dp(10);
        engIcon.setLayoutParams(eiLp);
        engTop.addView(engIcon);

        TextView engTitle = new TextView(this);
        engTitle.setText("ขับเคลื่อนด้วย QTensor Engine");
        engTitle.setTextColor(TEXT_PRIMARY);
        engTitle.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 15f);
        engTitle.setTypeface(Typeface.DEFAULT_BOLD);
        engTitle.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        engTop.addView(engTitle);

        TextView engBadge = new TextView(this);
        engBadge.setText("On-Device 100%");
        engBadge.setTextColor(ACCENT_EMERALD_DARK);
        engBadge.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11f);
        engBadge.setTypeface(Typeface.DEFAULT_BOLD);
        engBadge.setPadding(dp(10), dp(4), dp(10), dp(4));
        engBadge.setBackground(pillBg(0xFFECFDF5, 0, 10));
        engTop.addView(engBadge);
        engCard.addView(engTop);

        TextView engSpec = new TextView(this);
        engSpec.setText(
                "• เอนจินประมวลผล: QTensor Native Engine (C++20 · ARM64)\n"
                + "• การเร่งความเร็ว: ARMv8 NEON SIMD · Runtime FP16 · 16 KB Aligned\n"
                + "• สถาปัตยกรรม AI: Quad-Core (OCR + Layout + Table + Thai NLP)\n"
                + "• ความเป็นส่วนตัว: ทำงานบนเครื่อง 100% ไม่อัปโหลดเอกสารขึ้นคลาวด์\n"
                + "• ภาษาที่รองรับ: ภาษาไทย (OpenThai 2.2) + อังกฤษ + ตาราง");
        engSpec.setTextColor(TEXT_SECONDARY);
        engSpec.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.2f);
        engSpec.setLineSpacing(dp(2), 1.0f);
        engSpec.setPadding(0, dp(10), 0, 0);
        engCard.addView(engSpec);
        col.addView(engCard);

        TextView dirNote = new TextView(this);
        dirNote.setText("โฟลเดอร์เก็บโมเดล: " + catalog.getModelsDir().getAbsolutePath());
        dirNote.setTextColor(TEXT_SECONDARY);
        dirNote.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11f);
        col.addView(dirNote);

        scroll.addView(col);
        wrap.addView(scroll);
        return wrap;
    }

    private LinearLayout buildProPaywallShell() {
        LinearLayout wrap = new LinearLayout(this);
        wrap.setOrientation(LinearLayout.VERTICAL);

        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        col.setPadding(dp(18), dp(14), dp(18), dp(28));

        LinearLayout head = new LinearLayout(this);
        head.setOrientation(LinearLayout.HORIZONTAL);
        head.setGravity(Gravity.CENTER_VERTICAL);
        head.setPadding(0, dp(4), 0, dp(14));

        TextView backBtn = new TextView(this);
        backBtn.setText("← กลับ");
        backBtn.setTextColor(ACCENT_BLUE);
        backBtn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 15f);
        backBtn.setTypeface(Typeface.DEFAULT_BOLD);
        backBtn.setPadding(dp(4), dp(6), dp(14), dp(6));
        backBtn.setOnClickListener(v -> showProPaywall(false, null));

        TextView title = new TextView(this);
        title.setText("อัปเกรดเป็น Pro");
        title.setTextColor(TEXT_PRIMARY);
        title.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 20f);
        title.setTypeface(Typeface.create("sans-serif-medium", Typeface.BOLD));

        head.addView(backBtn);
        head.addView(title);
        col.addView(head);

        // Hero Pro Card
        LinearLayout heroCard = makeCardBox();
        heroCard.setGravity(Gravity.CENTER_HORIZONTAL);

        FrameLayout crownWell = LiquidGlass.iconWell(this, R.drawable.ic_crown, 52, 26, ACCENT_AMBER, true);
        LinearLayout.LayoutParams cwLp = new LinearLayout.LayoutParams(dp(52), dp(52));
        cwLp.bottomMargin = dp(10);
        crownWell.setLayoutParams(cwLp);
        heroCard.addView(crownWell);

        TextView pTitle = new TextView(this);
        pTitle.setText("QDoc Pro");
        pTitle.setTextColor(TEXT_PRIMARY);
        pTitle.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 20f);
        pTitle.setTypeface(Typeface.DEFAULT_BOLD);
        pTitle.setGravity(Gravity.CENTER);
        heroCard.addView(pTitle);

        LinearLayout priceRow = new LinearLayout(this);
        priceRow.setOrientation(LinearLayout.HORIZONTAL);
        priceRow.setGravity(Gravity.CENTER);
        priceRow.setPadding(0, dp(4), 0, dp(8));

        TextView pRegPrice = new TextView(this);
        pRegPrice.setText("ปกติ " + ProEntitlementManager.REGULAR_PRICE_DISPLAY);
        pRegPrice.setTextColor(TEXT_SECONDARY);
        pRegPrice.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13f);
        pRegPrice.setPaintFlags(pRegPrice.getPaintFlags() | Paint.STRIKE_THRU_TEXT_FLAG);
        pRegPrice.setPadding(0, 0, dp(8), 0);
        priceRow.addView(pRegPrice);

        TextView pPrice = new TextView(this);
        pPrice.setText(ProEntitlementManager.PRICE_DISPLAY + " · โปรเปิดตัว ซื้อขาดตลอดชีพ");
        pPrice.setTextColor(ACCENT_AMBER);
        pPrice.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14f);
        pPrice.setTypeface(Typeface.DEFAULT_BOLD);
        priceRow.addView(pPrice);
        heroCard.addView(priceRow);

        proStatusBadge = new TextView(this);
        proStatusBadge.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11.5f);
        proStatusBadge.setTypeface(Typeface.DEFAULT_BOLD);
        proStatusBadge.setPadding(dp(12), dp(4), dp(12), dp(4));
        heroCard.addView(proStatusBadge);

        proReasonTv = new TextView(this);
        proReasonTv.setTextColor(ACCENT_BLUE);
        proReasonTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
        proReasonTv.setTypeface(Typeface.DEFAULT_BOLD);
        proReasonTv.setGravity(Gravity.CENTER);
        proReasonTv.setPadding(dp(10), dp(8), dp(10), dp(4));
        heroCard.addView(proReasonTv);

        col.addView(heroCard);

        // Benefits Card
        LinearLayout featCard = makeCardBox();
        TextView featTitle = new TextView(this);
        featTitle.setText("ปลดล็อกความสามารถระดับมืออาชีพทั้งหมด");
        featTitle.setTextColor(TEXT_PRIMARY);
        featTitle.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14f);
        featTitle.setTypeface(Typeface.DEFAULT_BOLD);
        featTitle.setPadding(0, 0, 0, dp(10));
        featCard.addView(featTitle);

        String[] perks = new String[]{
                "• แชร์ไฟล์ตรงไป LINE, Email หรือแอปอื่นได้ทุกฟังก์ชัน",
                "• สแกนและแปลง PDF หลายหน้าพร้อมกันเป็น Word (.docx) ไม่จำกัดหน้า",
                "• บันทึกตารางเป็นไฟล์ Excel (.xlsx) และ Word (.docx) คงรูปคอลัมน์อัตโนมัติ",
                "• ส่งออกไฟล์เบลอข้อมูลสำคัญอัตโนมัติด้วย AI (PDPA) และตั้งรหัสผ่าน PDF 128-bit",
                "• บันทึกบัตรประชาชนและลายเซ็นในเอกสารส่วนตัวได้ไม่จำกัด"
        };
        for (String pk : perks) {
            TextView tv = new TextView(this);
            tv.setText(pk);
            tv.setTextColor(TEXT_SECONDARY);
            tv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.8f);
            tv.setPadding(0, dp(4), 0, dp(4));
            featCard.addView(tv);
        }
        col.addView(featCard);

        // CTA Card
        LinearLayout ctaCard = makeCardBox();
        proPrimaryBtn = new TextView(this);
        proPrimaryBtn.setGravity(Gravity.CENTER);
        proPrimaryBtn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14.5f);
        proPrimaryBtn.setTypeface(Typeface.DEFAULT_BOLD);
        proPrimaryBtn.setPadding(dp(16), dp(13), dp(16), dp(13));
        proPrimaryBtn.setOnClickListener(v -> {
            if (proManager.isPro()) {
                showProPaywall(false, null);
                return;
            }
            proManager.unlockProLocal();
            Toast.makeText(this, "ปลดล็อก QDoc Pro เรียบร้อยแล้ว ✓", Toast.LENGTH_SHORT).show();
            showProPaywall(false, null);
        });
        ctaCard.addView(proPrimaryBtn);

        TextView restoreBtn = new TextView(this);
        restoreBtn.setText("กู้คืนการซื้อ (Restore Purchase)");
        restoreBtn.setGravity(Gravity.CENTER);
        restoreBtn.setTextColor(ACCENT_BLUE);
        restoreBtn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
        restoreBtn.setTypeface(Typeface.DEFAULT_BOLD);
        restoreBtn.setPadding(dp(8), dp(12), dp(8), dp(4));
        restoreBtn.setOnClickListener(v -> {
            refreshAll();
            Toast.makeText(this,
                    proManager.isPro()
                            ? "พบสิทธิ์ Pro บนเครื่องนี้แล้ว ✓"
                            : "ยังไม่พบประวัติการซื้อ Pro (กำลังใช้โหมดทดสอบ)",
                    Toast.LENGTH_SHORT).show();
        });
        ctaCard.addView(restoreBtn);

        proResetBtn = new TextView(this);
        proResetBtn.setText("สลับกลับเป็นโหมดฟรี (สำหรับทดสอบ)");
        proResetBtn.setGravity(Gravity.CENTER);
        proResetBtn.setTextColor(TEXT_SECONDARY);
        proResetBtn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11.5f);
        proResetBtn.setPadding(dp(8), dp(8), dp(8), dp(4));
        proResetBtn.setOnClickListener(v -> {
            proManager.resetProLocal();
            pdpaMaskEnabled = false;
            if (isPdf && selectedPdfPages.size() > 1) {
                int keep = pdfPreviewIndex + 1;
                selectedPdfPages.clear();
                selectedPdfPages.add(keep);
            }
            Toast.makeText(this, "สลับกลับเป็นโหมดฟรีแล้ว", Toast.LENGTH_SHORT).show();
            refreshAll();
        });
        ctaCard.addView(proResetBtn);
        col.addView(ctaCard);

        scroll.addView(col);
        wrap.addView(scroll);
        return wrap;
    }

    private void refreshProPage() {
        if (proPrimaryBtn == null || proManager == null) return;
        boolean isPro = proManager.isPro();
        if (proReasonTv != null) {
            if (!isPro && pendingProReason != null && !pendingProReason.isEmpty()) {
                proReasonTv.setText("ปลดล็อกเพื่อใช้งาน: " + pendingProReason);
                proReasonTv.setVisibility(View.VISIBLE);
            } else {
                proReasonTv.setVisibility(View.GONE);
            }
        }
        if (isPro) {
            proStatusBadge.setText("สถานะ: ปลดล็อก Pro แล้ว ✓");
            proStatusBadge.setTextColor(ACCENT_EMERALD_DARK);
            proStatusBadge.setBackground(pillBg(0xFFECFDF5, 0xFFA7F3D0, 12));
            proPrimaryBtn.setText("ใช้งานฟีเจอร์ Pro ครบทั้งหมดแล้ว · กลับหน้าหลัก");
            proPrimaryBtn.setTextColor(Color.WHITE);
            proPrimaryBtn.setBackground(LiquidGlass.solidPill(this, 14, ACCENT_EMERALD));
            if (proResetBtn != null) proResetBtn.setVisibility(View.VISIBLE);
        } else {
            proStatusBadge.setText("สถานะ: รุ่นทดลองใช้ (จำกัดบางฟีเจอร์ Pro)");
            proStatusBadge.setTextColor(ACCENT_AMBER);
            proStatusBadge.setBackground(pillBg(0xFFFFFBEB, 0xFFFDE68A, 12));
            proPrimaryBtn.setText("ปลดล็อก Pro ถาวร " + ProEntitlementManager.PRICE_DISPLAY
                    + " (ปกติ " + ProEntitlementManager.REGULAR_PRICE_DISPLAY + ")");
            proPrimaryBtn.setTextColor(Color.WHITE);
            proPrimaryBtn.setBackground(LiquidGlass.solidPill(this, 14, ACCENT_AMBER));
            if (proResetBtn != null) proResetBtn.setVisibility(View.GONE);
        }
    }

    private void refreshCatalogPage() {
        if (catDualBadge == null) return;
        boolean allLoaded = (loadedKind != null && layoutReady && tableReady && nlpReady);
        boolean ocrInstalled = catalog.isTextInstalled();
        boolean layoutInstalled = catalog.isLayoutInstalled();
        boolean tableInstalled = catalog.isTableInstalled();
        boolean nlpInstalled = catalog.isNlpInstalled();
        catDualFilesInfo.setText(String.format(Locale.US,
                "• OpenThai 2.2 OCR: %s\n• PP-DocLayout-M AI Layout: %s\n• SLANet+ Table AI: %s\n• OpenThai 2.0 NLP Core: %s",
                (loadedKind != null) ? "โหลดพร้อมใช้ ✓" : (ocrInstalled ? "ติดตั้งแล้ว" : "รอติดตั้ง"),
                layoutReady ? "โหลดพร้อมใช้ ✓" : (layoutInstalled ? "ติดตั้งแล้ว" : "รอติดตั้ง"),
                tableReady ? "โหลดพร้อมใช้ ✓" : (tableInstalled ? "ติดตั้งแล้ว" : "รอติดตั้ง"),
                nlpReady ? "โหลดพร้อมใช้ ✓" : (nlpInstalled ? "ติดตั้งแล้ว" : "รอติดตั้ง")));

        if (allLoaded) {
            catDualBadge.setText("พร้อมใช้งานครบ");
            catDualBadge.setTextColor(ACCENT_EMERALD_DARK);
            catDualBadge.setBackground(pillBg(0xFFECFDF5, 0, 10));
            catDualBtn.setText("โหลดครบทั้ง 4 โมเดลพร้อมใช้ ✓");
            catDualBtn.setTextColor(ACCENT_EMERALD_DARK);
            catDualBtn.setBackground(pillBg(0xFFECFDF5, 0xFFA7F3D0, 12));
        } else {
            catDualBadge.setText(modelLoading ? "กำลังโหลด..." : "พร้อมติดตั้ง");
            catDualBadge.setTextColor(ACCENT_BLUE);
            catDualBadge.setBackground(pillBg(0xFFEFF6FF, 0, 10));
            catDualBtn.setText("ติดตั้งและโหลดครบทั้ง 4 โมเดล");
            catDualBtn.setTextColor(Color.WHITE);
            catDualBtn.setBackground(LiquidGlass.solidPill(this, 12, ACCENT_EMERALD));
        }
    }

    private void showApacheLicenseDialog() {
        new AlertDialog.Builder(this)
                .setTitle("Open Source Licenses")
                .setMessage("• PP-DocLayout-M & SLANet_plus (PaddleOCR / PaddlePaddle Authors)\n"
                        + "  License: Apache License, Version 2.0\n"
                        + "  https://www.apache.org/licenses/LICENSE-2.0\n\n"
                        + "โมเดลทั้ง 4 ตัวทำงานแบบออฟไลน์ภายในแอป 100%")
                .setPositiveButton("ตกลง", null)
                .show();
    }

    // ---------------- MODEL LOADING ----------------
    private void installAndLoadAllModels() {
        if (modelLoading || isOcrRunning) return;
        modelLoading = true;
        catProgress.setVisibility(View.VISIBLE);
        catStatusText.setVisibility(View.VISIBLE);
        catStatusText.setText("กำลังติดตั้งและโหลด OCR + AI Layout + Table AI + OpenThai NLP ทั้ง 4 โมเดล...");
        refreshAll();

        executor.execute(() -> {
            if (nativeHandle == 0L) nativeHandle = QTensorOcrNative.nativeCreate(4);
            boolean ok = installAndLoadAllInternal();
            mainHandler.post(() -> {
                modelLoading = false;
                catProgress.setVisibility(View.GONE);
                catStatusText.setVisibility(View.GONE);
                refreshAll();
                if (ok) {
                    Toast.makeText(this, "โหลดครบทั้ง 4 โมเดลพร้อมใช้งานแล้ว ✓", Toast.LENGTH_SHORT).show();
                    showCatalog(false);
                } else {
                    Toast.makeText(this, "โหลดโมเดลไม่สำเร็จ", Toast.LENGTH_LONG).show();
                }
            });
        });
    }

    private boolean installAndLoadAllInternal() {
        try {
            if (nativeHandle == 0L) nativeHandle = QTensorOcrNative.nativeCreate(4);
            if (nativeHandle == 0L) return false;
            if (!catalog.isTextInstalled()) catalog.installBundledTextModel();
            File fTxt = catalog.findFile(ModelCatalogManager.FILE_TEXT_QOCR);
            int rcOcr = QTensorOcrNative.nativeLoadText(nativeHandle, fTxt.getAbsolutePath());
            if (rcOcr == 0) {
                loadedKind = ModelCatalogManager.ModelKind.HYBRID_FUSION;
                catalog.setPreferredKind(loadedKind);
                mainHandler.post(this::refreshAll);
            }
            File layoutFile = catalog.installBundledLayoutModel();
            int rcLay = QTensorOcrNative.nativeLoadLayout(nativeHandle, layoutFile.getAbsolutePath());
            Log.i("QTensorOCR", "nativeLoadLayout rc=" + rcLay + " path=" + layoutFile.getAbsolutePath()
                    + " size=" + layoutFile.length());
            layoutReady = (rcLay == 0);
            File tableFile = catalog.installBundledTableModel();
            int rcTbl = QTensorOcrNative.nativeLoadTable(nativeHandle, tableFile.getAbsolutePath());
            Log.i("QTensorOCR", "nativeLoadTable rc=" + rcTbl + " path=" + tableFile.getAbsolutePath()
                    + " size=" + tableFile.length());
            tableReady = (rcTbl == 0);
            File nlpFile = catalog.installBundledNlpModel();
            int rcNlp = QTensorOcrNative.nativeLoadNlp(nativeHandle, nlpFile.getAbsolutePath());
            Log.i("QTensorOCR", "nativeLoadNlp rc=" + rcNlp + " path=" + nlpFile.getAbsolutePath()
                    + " size=" + nlpFile.length());
            nlpReady = (rcNlp == 0);
            mainHandler.post(this::refreshAll);
            return (rcOcr == 0 && rcLay == 0 && rcTbl == 0 && rcNlp == 0);
        } catch (Exception e) {
            Log.e("QTensorOCR", "installAndLoadAllInternal failed", e);
            return false;
        }
    }

    // ---------------- PICKERS & CAMERA ----------------
    private void pickFileOrImage() {
        if (isOcrRunning) return;
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("*/*");
        intent.putExtra(Intent.EXTRA_MIME_TYPES, new String[]{"image/*", "application/pdf"});
        startActivityForResult(intent, REQ_PICK_DOC);
    }

    private void pickImportFile(int reqCode) {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("*/*");
        startActivityForResult(i, reqCode);
    }

    private void startCamera() {
        if (isOcrRunning) return;
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.CAMERA}, REQ_CAMERA_PERM);
            return;
        }
        File outFile = new File(getCacheDir(), "camera_capture_raw.jpg");
        pendingCameraUri = Uri.fromFile(outFile);
        Intent i = new Intent(this, DocumentCameraActivity.class);
        i.putExtra(DocumentCameraActivity.EXTRA_OUTPUT_PATH, outFile.getAbsolutePath());
        startActivityForResult(i, REQ_CAMERA_CAPTURE);
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == REQ_CAMERA_PERM && grantResults.length > 0
                && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            startCamera();
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK) return;

        if (requestCode == REQ_PICK_DOC && data != null && data.getData() != null) {
            Uri uri = data.getData();
            String mime = getContentResolver().getType(uri);
            String name = queryDisplayName(uri, "document");
            if ((mime != null && mime.toLowerCase(Locale.US).contains("pdf"))
                    || name.toLowerCase(Locale.US).endsWith(".pdf")) {
                handlePickedPdf(uri, name);
            } else {
                handlePickedImage(uri, name, false);
            }
        } else if (requestCode == REQ_CAMERA_CAPTURE) {
            String outPath = (data != null) ? data.getStringExtra(DocumentCameraActivity.EXTRA_OUTPUT_PATH) : null;
            File capFile = (outPath != null && !outPath.isEmpty())
                    ? new File(outPath)
                    : new File(getCacheDir(), "camera_capture_raw.jpg");
            if (capFile.exists() && capFile.length() > 0) {
                executor.execute(() -> handlePickedImageFile(capFile, "camera_photo.jpg", true, true));
            }
        } else if (requestCode == REQ_SAVE_DOCX && data != null && data.getData() != null) {
            writeExportedDocx(data.getData());
        } else if (requestCode == REQ_SAVE_TXT && data != null && data.getData() != null) {
            writeExportedTxt(data.getData());
        } else if (requestCode == REQ_IMAGE_TO_PDF && data != null) {
            String pdfPath = data.getStringExtra(ImageToPdfActivity.EXTRA_OCR_PDF_PATH);
            String imgPath = data.getStringExtra(PdfToImagesActivity.EXTRA_OCR_IMAGE_PATH);
            if (pdfPath != null && !pdfPath.isEmpty()) {
                File src = new File(pdfPath);
                if (src.exists() && src.length() > 0) {
                    executor.execute(() -> {
                        try {
                            File dst = new File(getCacheDir(), "selected_input.pdf");
                            if (!src.getCanonicalPath().equals(dst.getCanonicalPath())) {
                                copyFileBytes(src, dst);
                            }
                            loadLocalPdfFile(dst, src.getName(), false);
                        } catch (Exception e) {
                            mainHandler.post(() -> Toast.makeText(this, "เปิด PDF ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show());
                        }
                    });
                }
            } else if (imgPath != null && !imgPath.isEmpty()) {
                File img = new File(imgPath);
                if (img.exists() && img.length() > 0) {
                    executor.execute(() -> {
                        mainHandler.post(() -> mainTabIndex = 0);
                        handlePickedImageFile(img, img.getName(), true, false);
                    });
                }
            }
        } else if (requestCode == REQ_PICK_PDF_FOR_DOCX && data != null && data.getData() != null) {
            handlePickedPdfForDocx(data.getData(), queryDisplayName(data.getData(), "document.pdf"));
        } else if (requestCode == REQ_SAVE_CONVERTED_DOCX && data != null && data.getData() != null) {
            writeConvertedDocxToUri(data.getData());
        } else if (requestCode == REQ_PICK_DOCX_FOR_PDF && data != null && data.getData() != null) {
            handlePickedDocxForPdf(data.getData(), queryDisplayName(data.getData(), "document.docx"));
        } else if (requestCode == REQ_SAVE_CONVERTED_PDF && data != null && data.getData() != null) {
            writeConvertedPdfToUri(data.getData());
        } else if (requestCode == REQ_PICK_FOR_EXCEL && data != null && data.getData() != null) {
            handlePickedForExcel(data.getData(), queryDisplayName(data.getData(), "table_doc"));
        } else if (requestCode == REQ_SAVE_CONVERTED_XLSX && data != null && data.getData() != null) {
            writeConvertedXlsxToUri(data.getData());
        }
    }

    private String queryDisplayName(Uri uri, String fallback) {
        try (Cursor c = getContentResolver().query(uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (c != null && c.moveToFirst()) {
                String n = c.getString(0);
                if (n != null && !n.trim().isEmpty()) return n;
            }
        } catch (Exception ignored) {}
        return fallback;
    }

    private void copyUriToFile(Uri uri, File dst) throws Exception {
        try (InputStream in = getContentResolver().openInputStream(uri);
             FileOutputStream out = new FileOutputStream(dst)) {
            if (in == null) throw new IllegalStateException("Cannot open input stream");
            byte[] buf = new byte[65536];
            int n;
            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
            out.flush();
        }
    }

    private void setPreviewThumb(Bitmap bmp) {
        if (previewThumbBmp != null && !previewThumbBmp.isRecycled()) {
            previewThumbBmp.recycle();
        }
        previewThumbBmp = bmp;
    }

    private void handlePickedPdf(Uri uri, String name) {
        executor.execute(() -> {
            try {
                File pdfFile = new File(getCacheDir(), "selected_input.pdf");
                copyUriToFile(uri, pdfFile);
                loadLocalPdfFile(pdfFile, name, false);
            } catch (Exception e) {
                mainHandler.post(() -> Toast.makeText(this, "เปิด PDF ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    private void loadLocalPdfFile(File pdfFile, String name, boolean selectAllPages) throws Exception {
        Bitmap thumb = null;
        int pages = 0;
        try (ParcelFileDescriptor pfd = ParcelFileDescriptor.open(pdfFile, ParcelFileDescriptor.MODE_READ_ONLY);
             PdfRenderer renderer = new PdfRenderer(pfd)) {
            pages = renderer.getPageCount();
            if (pages > 0) {
                thumb = renderPdfPreviewBitmap(renderer, 0);
            }
        }

        final Bitmap finalThumb = thumb;
        final int finalPages = pages;
        mainHandler.post(() -> {
            mainTabIndex = 0;
            isPdf = true;
            currentInputFile = pdfFile;
            currentDisplayName = name;
            pdfPageCount = finalPages;
            pdfPreviewIndex = 0;
            selectedPdfPages.clear();
            if (selectAllPages) {
                for (int p = 1; p <= finalPages; p++) selectedPdfPages.add(p);
            } else if (finalPages > 0) {
                selectedPdfPages.add(1);
            }
            setPreviewThumb(finalThumb);
            refreshOcrPage();
            if (finalPages > 0) {
                Toast.makeText(this,
                        selectAllPages
                                ? String.format(Locale.US, "โหลด PDF (%d หน้า) แล้ว", finalPages)
                                : String.format(Locale.US, "โหลด PDF (%d หน้า) · เลือกหน้า 1 พร้อมสแกนแล้ว", finalPages),
                        Toast.LENGTH_SHORT).show();
            }
        });
    }

    private void reloadPdfPreviewPage() {
        if (!isPdf || currentInputFile == null) return;
        final int idx = pdfPreviewIndex;
        executor.execute(() -> {
            try (ParcelFileDescriptor pfd = ParcelFileDescriptor.open(currentInputFile, ParcelFileDescriptor.MODE_READ_ONLY);
                 PdfRenderer renderer = new PdfRenderer(pfd)) {
                if (idx >= 0 && idx < renderer.getPageCount()) {
                    Bitmap thumb = renderPdfPreviewBitmap(renderer, idx);
                    mainHandler.post(() -> {
                        setPreviewThumb(thumb);
                        refreshOcrPage();
                    });
                }
            } catch (Exception ignored) {}
        });
    }

    private static Bitmap autoTrimWhiteMargins(Bitmap src) {
        if (src == null) return null;
        final int w = src.getWidth();
        final int h = src.getHeight();
        if (w < 32 || h < 32) return src;
        int[] pixels = new int[w * h];
        src.getPixels(pixels, 0, w, 0, 0, w, h);

        int minX = w, minY = h, maxX = -1, maxY = -1;
        for (int y = 0; y < h; y += 2) {
            int rowOff = y * w;
            for (int x = 0; x < w; x += 2) {
                int p = pixels[rowOff + x];
                int r = (p >> 16) & 0xFF;
                int g = (p >> 8) & 0xFF;
                int b = p & 0xFF;
                if (r < 245 || g < 245 || b < 245) {
                    if (x < minX) minX = x;
                    if (x > maxX) maxX = x;
                    if (y < minY) minY = y;
                    if (y > maxY) maxY = y;
                }
            }
        }
        if (maxX <= minX || maxY <= minY) return src;

        int cw = maxX - minX + 1;
        int ch = maxY - minY + 1;
        if ((long) cw * ch > (long) (w * h * 0.92f)) return src;

        int padX = Math.max(12, Math.round(cw * 0.02f));
        int padY = Math.max(12, Math.round(ch * 0.02f));
        int cx = Math.max(0, minX - padX);
        int cy = Math.max(0, minY - padY);
        int cwOut = Math.min(w - cx, (maxX + padX + 1) - cx);
        int chOut = Math.min(h - cy, (maxY + padY + 1) - cy);
        if (cwOut < 16 || chOut < 16) return src;
        return Bitmap.createBitmap(src, cx, cy, cwOut, chOut);
    }

    private static Bitmap renderPdfPreviewBitmap(PdfRenderer renderer, int zeroIndex) {
        try (PdfRenderer.Page page = renderer.openPage(zeroIndex)) {
            int tw = 520;
            int th = Math.max(180, Math.round(520f * page.getHeight() / Math.max(1, page.getWidth())));
            Bitmap thumb = Bitmap.createBitmap(tw, th, Bitmap.Config.ARGB_8888);
            thumb.eraseColor(Color.WHITE);
            page.render(thumb, null, null, PdfRenderer.Page.RENDER_MODE_FOR_DISPLAY);
            return thumb;
        }
    }

    private static Bitmap decodeSafeBitmap(File file, int maxSide, boolean highColor) {
        BitmapFactory.Options bounds = new BitmapFactory.Options();
        bounds.inJustDecodeBounds = true;
        BitmapFactory.decodeFile(file.getAbsolutePath(), bounds);
        int rawMax = Math.max(bounds.outWidth, bounds.outHeight);
        int sample = 1;
        while (rawMax > 0 && (rawMax / sample) > maxSide) {
            sample *= 2;
        }
        BitmapFactory.Options opts = new BitmapFactory.Options();
        opts.inSampleSize = sample;
        opts.inPreferredConfig = highColor ? Bitmap.Config.ARGB_8888 : Bitmap.Config.RGB_565;
        return BitmapFactory.decodeFile(file.getAbsolutePath(), opts);
    }

    private static void copyFileBytes(File src, File dst) throws Exception {
        byte[] buf = new byte[16384];
        try (FileInputStream fis = new FileInputStream(src);
             FileOutputStream fos = new FileOutputStream(dst)) {
            int n;
            while ((n = fis.read(buf)) > 0) fos.write(buf, 0, n);
        }
    }

    private void handlePickedImage(Uri uri, String name, final boolean openCropAfter) {
        executor.execute(() -> {
            File rawCopy = new File(getCacheDir(), "selected_raw_img");
            try {
                copyUriToFile(uri, rawCopy);
                handlePickedImageFile(rawCopy, name, openCropAfter, true);
            } catch (Exception e) {
                if (rawCopy.exists()) rawCopy.delete();
                mainHandler.post(() -> Toast.makeText(this, "โหลดรูปไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    private void handlePickedImageFile(File rawFile, String name, final boolean openCropAfter, final boolean deleteSource) {
        try {
            int rotDeg = 0;
            try {
                ExifInterface exif = new ExifInterface(rawFile.getAbsolutePath());
                int ori = exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL);
                if (ori == ExifInterface.ORIENTATION_ROTATE_90) rotDeg = 90;
                else if (ori == ExifInterface.ORIENTATION_ROTATE_180) rotDeg = 180;
                else if (ori == ExifInterface.ORIENTATION_ROTATE_270) rotDeg = 270;
            } catch (Exception ignored) {}

            BitmapFactory.Options bounds = new BitmapFactory.Options();
            bounds.inJustDecodeBounds = true;
            BitmapFactory.decodeFile(rawFile.getAbsolutePath(), bounds);
            int rawW = bounds.outWidth;
            int rawH = bounds.outHeight;
            int rawMax = Math.max(rawW, rawH);
            if (rawW <= 0 || rawH <= 0) throw new IllegalStateException("ไม่สามารถถอดรหัสรูปภาพได้");

            File origJpg = new File(getCacheDir(), "selected_orig.jpg");
            File preFilterJpg = new File(getCacheDir(), "selected_prefilter.jpg");
            File normJpg = new File(getCacheDir(), "selected_input.jpg");
            final int fw;
            final int fh;
            Bitmap thumb;

            if (rotDeg == 0 && rawMax <= 3200) {
                copyFileBytes(rawFile, origJpg);
                copyFileBytes(origJpg, preFilterJpg);
                copyFileBytes(origJpg, normJpg);
                fw = rawW;
                fh = rawH;
                thumb = decodeSafeBitmap(origJpg, 1080, false);
                if (thumb == null) throw new IllegalStateException("ไม่สามารถถอดรหัสรูปภาพได้");
                int tmax = Math.max(thumb.getWidth(), thumb.getHeight());
                if (tmax > 1080) {
                    float s = 1080.0f / tmax;
                    Bitmap scaled = Bitmap.createScaledBitmap(thumb,
                            Math.max(32, Math.round(thumb.getWidth() * s)),
                            Math.max(32, Math.round(thumb.getHeight() * s)), true);
                    thumb.recycle();
                    thumb = scaled;
                }
            } else {
                Bitmap bmp = decodeSafeBitmap(rawFile, 4200, true);
                if (bmp == null) throw new IllegalStateException("ไม่สามารถถอดรหัสรูปภาพได้");
                if (rotDeg != 0) {
                    Matrix m = new Matrix();
                    m.postRotate(rotDeg);
                    Bitmap rot = Bitmap.createBitmap(bmp, 0, 0, bmp.getWidth(), bmp.getHeight(), m, true);
                    bmp.recycle();
                    bmp = rot;
                }

                int w = bmp.getWidth(), h = bmp.getHeight();
                if (Math.max(w, h) > 3072) {
                    float s = 3072f / Math.max(w, h);
                    Bitmap scaled = Bitmap.createScaledBitmap(bmp, Math.max(1, Math.round(w * s)), Math.max(1, Math.round(h * s)), true);
                    bmp.recycle();
                    bmp = scaled;
                }

                try (FileOutputStream fos = new FileOutputStream(origJpg)) {
                    bmp.compress(Bitmap.CompressFormat.JPEG, 96, fos);
                }
                copyFileBytes(origJpg, preFilterJpg);
                copyFileBytes(origJpg, normJpg);

                float prevScale = Math.min(1.0f, 1080.0f / Math.max(1, Math.max(bmp.getWidth(), bmp.getHeight())));
                thumb = Bitmap.createScaledBitmap(bmp,
                        Math.max(32, Math.round(bmp.getWidth() * prevScale)),
                        Math.max(32, Math.round(bmp.getHeight() * prevScale)), true);
                fw = bmp.getWidth();
                fh = bmp.getHeight();
                bmp.recycle();
            }

            final Bitmap finalThumb = thumb;
            mainHandler.post(() -> {
                isPdf = false;
                originalCropSourceFile = origJpg;
                ocrPreFilterSourceFile = preFilterJpg;
                ocrImageFilterMode = DocumentImageFilter.MODE_ORIGINAL;
                currentInputFile = normJpg;
                currentDisplayName = name;
                pdfPageCount = 0;
                pdfPreviewIndex = 0;
                selectedPdfPages.clear();
                previewImgW = fw;
                previewImgH = fh;
                setPreviewThumb(finalThumb);
                refreshOcrPage();
                if (openCropAfter) openCropOverlay();
            });
        } catch (Exception e) {
            mainHandler.post(() -> Toast.makeText(this, "โหลดรูปไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show());
        } finally {
            if (deleteSource && rawFile.exists()) rawFile.delete();
        }
    }

    private void openCropOverlay() {
        final File src = (originalCropSourceFile != null && originalCropSourceFile.exists())
                ? originalCropSourceFile : currentInputFile;
        if (src == null || !src.exists() || cropView == null) return;
        executor.execute(() -> {
            try {
                Bitmap disp = decodeSafeBitmap(src, 1600, false);
                if (disp == null) return;
                final float[] autoQuad = DocumentCropView.autoDetectDocumentQuad(disp);
                mainHandler.post(() -> {
                    if (cropOverlayBmp != null && !cropOverlayBmp.isRecycled()) cropOverlayBmp.recycle();
                    cropOverlayBmp = disp;
                    cropView.setImageBitmap(cropOverlayBmp, autoQuad);
                    showCropOverlay(true);
                });
            } catch (Exception e) {
                mainHandler.post(() -> Toast.makeText(this, "เปิดหน้าครอบตัดไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_SHORT).show());
            }
        });
    }

    private void confirmCropAndDewarp() {
        final File src = (originalCropSourceFile != null && originalCropSourceFile.exists())
                ? originalCropSourceFile : currentInputFile;
        if (src == null || !src.exists() || cropView == null) {
            showCropOverlay(false);
            return;
        }
        final float[] q = cropView.getQuadCopy();
        executor.execute(() -> {
            try {
                Bitmap full = decodeSafeBitmap(src, 4200, true);
                if (full == null) throw new IllegalStateException("Cannot decode original image");
                Bitmap warped = DocumentCropView.warpPerspective(full, q, 2560);
                if (warped != full) full.recycle();

                File preFlt = new File(getCacheDir(), "selected_prefilter.jpg");
                File outJpg = new File(getCacheDir(), "selected_input.jpg");
                try (FileOutputStream fos = new FileOutputStream(preFlt)) {
                    warped.compress(Bitmap.CompressFormat.JPEG, 96, fos);
                }
                copyFileBytes(preFlt, outJpg);
                float prevScale = Math.min(1.0f, 1080.0f / Math.max(1, Math.max(warped.getWidth(), warped.getHeight())));
                Bitmap thumb = Bitmap.createScaledBitmap(warped,
                        Math.max(32, Math.round(warped.getWidth() * prevScale)),
                        Math.max(32, Math.round(warped.getHeight() * prevScale)), true);
                final int fw = warped.getWidth(), fh = warped.getHeight();
                warped.recycle();

                mainHandler.post(() -> {
                    ocrPreFilterSourceFile = preFlt;
                    ocrImageFilterMode = DocumentImageFilter.MODE_ORIGINAL;
                    currentInputFile = outJpg;
                    previewImgW = fw;
                    previewImgH = fh;
                    setPreviewThumb(thumb);
                    showCropOverlay(false);
                });
            } catch (Exception e) {
                mainHandler.post(() -> Toast.makeText(this, "ครอบตัดภาพไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    private void applyOcrImageFilter(final int targetMode) {
        final File src = (ocrPreFilterSourceFile != null && ocrPreFilterSourceFile.exists())
                ? ocrPreFilterSourceFile : currentInputFile;
        if (src == null || !src.exists() || isOcrRunning) return;
        executor.execute(() -> {
            try {
                Bitmap base = decodeSafeBitmap(src, 3072, false);
                if (base == null) return;
                Bitmap out = DocumentImageFilter.applyToBitmap(base, targetMode);
                if (out != base) base.recycle();

                File outJpg = new File(getCacheDir(), "selected_input.jpg");
                try (FileOutputStream fos = new FileOutputStream(outJpg)) {
                    out.compress(Bitmap.CompressFormat.JPEG, 95, fos);
                    fos.flush();
                }
                float s = Math.min(1.0f, 1080.0f / Math.max(1, Math.max(out.getWidth(), out.getHeight())));
                Bitmap thumb = Bitmap.createScaledBitmap(out,
                        Math.max(32, Math.round(out.getWidth() * s)),
                        Math.max(32, Math.round(out.getHeight() * s)), true);
                out.recycle();

                mainHandler.post(() -> {
                    currentInputFile = outJpg;
                    ocrImageFilterMode = targetMode;
                    setPreviewThumb(thumb);
                    refreshOcrPage();
                });
            } catch (Exception e) {
                mainHandler.post(() -> Toast.makeText(this, "ปรับโทนภาพไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_SHORT).show());
            }
        });
    }

    // ---------------- SCANNING & LIVE STREAMING ----------------
    private void onScanClicked() {
        if (isOcrRunning) return;
        if (loadedKind == null) {
            Toast.makeText(this, "โมเดลยังไม่พร้อม กรุณาติดตั้งหรือโหลดโมเดลก่อน", Toast.LENGTH_SHORT).show();
            showCatalog(true);
            return;
        }
        if (currentInputFile == null || !currentInputFile.exists()) {
            Toast.makeText(this, "กรุณาเลือกไฟล์ PDF, รูปภาพ หรือถ่ายภาพก่อน", Toast.LENGTH_SHORT).show();
            return;
        }

        final ModelCatalogManager.ModelKind activeKind = ModelCatalogManager.ModelKind.HYBRID_FUSION;
        final boolean scanPdf = isPdf;
        final File srcFile = currentInputFile;
        final int activeRes = 0;
        final boolean isDetailed = detailedMode;
        final int pdfOutRes = isDetailed ? 3508 : 2048;
        final List<Integer> pagesToScan = new ArrayList<>();
        if (scanPdf) {
            for (int p = 1; p <= pdfPageCount; p++) {
                if (selectedPdfPages.contains(p)) pagesToScan.add(p);
            }
            if (pagesToScan.isEmpty()) pagesToScan.add(pdfPreviewIndex + 1);
            if (pagesToScan.size() > 1 && (proManager == null || !proManager.isPro())) {
                showProPaywall(true, "แปลง PDF หลายหน้าพร้อมกัน");
                return;
            }
        } else {
            pagesToScan.add(1);
        }
        final int totalPages = pagesToScan.size();

        isOcrRunning = true;
        cancelRequested = false;
        ocrProgressPct = 2;
        rawScanMarkdown = "";
        cleanScanText = "";
        ocrLiveSpeedText = "";
        pdpaMaskEnabled = false;
        isNlpRunning = false;
        nlpScanGen++;
        nlpCardExpanded = false;
        nlpEntities = new ArrayList<>();
        maskedScanMarkdown = "";
        maskedCleanText = "";
        nlpSuggestedName = "";
        nlpStatusMsg = "";
        final long currentNlpGen = nlpScanGen;
        final String resTag = detailedMode ? "ละเอียด" : "เร็ว · แนะนำ";
        ocrStatusText = (activeKind == ModelCatalogManager.ModelKind.HYBRID_FUSION)
                ? String.format(Locale.US, "กำลังอ่าน 2K + ผสานข้อความ (%s)...", resTag)
                : ((activeKind == ModelCatalogManager.ModelKind.OCR_MARKDOWN)
                    ? String.format(Locale.US, "กำลังเตรียมเข้ารหัสภาพ (%s)...", resTag)
                    : "กำลังประมวลผล OCR-Text...");
        refreshOcrPage();

        executor.execute(() -> {
            final long scanStartMs = SystemClock.uptimeMillis();
            final StringBuilder combinedDoc = new StringBuilder();
            final int[] totalLines = new int[]{0};
            final int[] totalTokens = new int[]{0};
            final long[] lastUiMs = new long[]{0L};
            final long[] lastMdRenderMs = new long[]{0L};
            String finalSummary = "";

            try {
                QTensorOcrNative.nativeSetQualityMode(nativeHandle, isDetailed);
                File tmpPageJpg = new File(getCacheDir(), "pdf_page_render.jpg");
                for (int idx = 0; idx < totalPages; idx++) {
                    if (cancelRequested) break;
                    final int pageOneBased = pagesToScan.get(idx);
                    final int pageIdxFinal = idx;
                    final String pageHeader = (totalPages > 1)
                            ? ((idx > 0 ? "\n\n<!-- PAGE_BREAK -->\n" : "")
                                + "## หน้า " + pageOneBased + " / " + totalPages + "\n\n")
                            : "";
                    final String prefixDoc = combinedDoc.toString() + pageHeader;

                    File targetImageFile = srcFile;
                    if (scanPdf) {
                        ocrStatusText = String.format(Locale.US, "กำลังเรนเดอร์หน้า %d/%d...", pageOneBased, totalPages);
                        ocrProgressPct = Math.max(1, (pageIdxFinal * 100 + 2) / totalPages);
                        mainHandler.post(() -> {
                            if (ocrPhaseTv != null) ocrPhaseTv.setText(ocrStatusText);
                            if (ocrProgressBar != null) ocrProgressBar.setProgress(ocrProgressPct);
                        });

                        try (ParcelFileDescriptor pfd = ParcelFileDescriptor.open(srcFile, ParcelFileDescriptor.MODE_READ_ONLY);
                             PdfRenderer renderer = new PdfRenderer(pfd);
                             PdfRenderer.Page page = renderer.openPage(pageOneBased - 1)) {
                            // Render full A4 PDF cleanly at pdfOutRes preserving true page margins & aspect ratio
                            int renderLong = Math.max(pdfOutRes, 1280);
                            float rScale = (float) renderLong / Math.max(1, Math.max(page.getWidth(), page.getHeight()));
                            int rw = Math.max(64, Math.round(page.getWidth() * rScale));
                            int rh = Math.max(64, Math.round(page.getHeight() * rScale));
                            Bitmap rawBmp = Bitmap.createBitmap(rw, rh, Bitmap.Config.ARGB_8888);
                            rawBmp.eraseColor(Color.WHITE);
                            page.render(rawBmp, null, null, PdfRenderer.Page.RENDER_MODE_FOR_PRINT);

                            try (FileOutputStream fos = new FileOutputStream(tmpPageJpg)) {
                                rawBmp.compress(Bitmap.CompressFormat.JPEG, 95, fos);
                            }
                            rawBmp.recycle();
                        }
                        targetImageFile = tmpPageJpg;
                    }

                    if (activeKind == ModelCatalogManager.ModelKind.HYBRID_FUSION) {
                        String jsonStr = QTensorOcrNative.nativeRunHybridStream(
                                nativeHandle, targetImageFile.getAbsolutePath(), activeRes, 2048,
                                new QTensorOcrNative.StreamCallback() {
                                    @Override
                                    public void onProgress(int pct, String phase) {
                                        long now = SystemClock.uptimeMillis();
                                        if (pct < 95 && now - lastUiMs[0] < 120L) return;
                                        lastUiMs[0] = now;
                                        String pfx = (totalPages > 1) ? ("[" + (pageIdxFinal + 1) + "/" + totalPages + "] ") : "";
                                        final int ovPct = Math.max(1, Math.min(99, (pageIdxFinal * 100 + pct) / totalPages));
                                        final String friendly = pfx + (phase != null ? phase : "กำลังผสาน Layout...");
                                        final String speed = String.format(Locale.US, "⏱ %.1fs", (now - scanStartMs) / 1000.0);
                                        ocrStatusText = friendly;
                                        ocrLiveSpeedText = speed;
                                        ocrProgressPct = ovPct;
                                        mainHandler.post(() -> {
                                            if (ocrPhaseTv != null) ocrPhaseTv.setText(friendly);
                                            if (ocrSpeedTv != null) ocrSpeedTv.setText(speed);
                                            if (ocrProgressBar != null) ocrProgressBar.setProgress(ovPct);
                                        });
                                    }

                                    @Override
                                    public void onPartialMarkdown(int tokens, String markdown) {
                                        final String fullMd = prefixDoc + (markdown != null ? markdown : "");
                                        rawScanMarkdown = fullMd;
                                        mainHandler.post(() -> {
                                            if (ocrResultBox != null && !fullMd.isEmpty()) {
                                                MarkdownRenderer.renderAiMessage(MainActivity.this, ocrResultBox, fullMd, true, true);
                                            }
                                        });
                                    }
                                });
                        JSONObject obj = new JSONObject(jsonStr);
                        if (!obj.optBoolean("ok", false)) {
                            throw new IllegalStateException("หน้า " + pageOneBased + ": " + obj.optString("error", "Hybrid OCR failed"));
                        }
                        String mdText = obj.optString("text", "");
                        totalLines[0] += obj.optInt("lines", 0);
                        totalTokens[0] += obj.optInt("tokens", 0);
                        if (!mdText.trim().isEmpty()) {
                            combinedDoc.append(pageHeader).append(mdText.trim());
                            rawScanMarkdown = combinedDoc.toString();
                        }
                        if (obj.optBoolean("cancelled", false)) cancelRequested = true;
                    } else if (activeKind == ModelCatalogManager.ModelKind.OCR_MARKDOWN) {
                        final long[] firstTokMs = new long[]{0L};
                        String jsonStr = QTensorOcrNative.nativeRunMarkdownStream(
                                nativeHandle, targetImageFile.getAbsolutePath(), activeRes, 2048,
                                new QTensorOcrNative.StreamCallback() {
                                    @Override
                                    public void onProgress(int pct, String phase) {
                                        long now = SystemClock.uptimeMillis();
                                        if (pct < 72 && now - lastUiMs[0] < 120L) return;
                                        lastUiMs[0] = now;
                                        String pfx = (totalPages > 1) ? ("[" + (pageIdxFinal + 1) + "/" + totalPages + "] ") : "";
                                        String friendly;
                                        if (phase != null && phase.startsWith("Vision ")) {
                                            friendly = pfx + "เข้ารหัสภาพ (" + phase + ")";
                                        } else if (phase != null && phase.startsWith("Prefill")) {
                                            friendly = pfx + "ประมวลผลโทเคนภาพ (" + phase + ")";
                                        } else {
                                            friendly = pfx + "กำลังสร้างข้อความจัดหน้า...";
                                        }
                                        final int ovPct = Math.max(1, Math.min(99, (pageIdxFinal * 100 + pct) / totalPages));
                                        final String speed = String.format(Locale.US, "⏱ %.1fs", (now - scanStartMs) / 1000.0);
                                        ocrStatusText = friendly;
                                        ocrLiveSpeedText = speed;
                                        ocrProgressPct = ovPct;
                                        mainHandler.post(() -> {
                                            if (ocrPhaseTv != null) ocrPhaseTv.setText(friendly);
                                            if (ocrSpeedTv != null) ocrSpeedTv.setText(speed);
                                            if (ocrProgressBar != null) ocrProgressBar.setProgress(ovPct);
                                        });
                                    }

                                    @Override
                                    public void onPartialMarkdown(int tokens, String markdown) {
                                        long now = SystemClock.uptimeMillis();
                                        if (firstTokMs[0] == 0L) firstTokMs[0] = now;
                                        double tps = tokens * 1000.0 / Math.max(1L, now - firstTokMs[0]);
                                        double elSec = (now - scanStartMs) / 1000.0;
                                        int pagePct = 72 + (int) (27.0 * (1.0 - Math.exp(-tokens / 450.0)));
                                        final int ovPct = Math.max(1, Math.min(99, (pageIdxFinal * 100 + pagePct) / totalPages));
                                        final String speed = String.format(Locale.US, "⚡ %.1f tok/s · %d tok · %.1fs",
                                                tps, totalTokens[0] + tokens, elSec);
                                        final String phase = (totalPages > 1)
                                                ? String.format(Locale.US, "กำลังอ่านหน้า %d/%d...", pageIdxFinal + 1, totalPages)
                                                : "กำลังสร้างข้อความจัดหน้า...";
                                        final String fullMd = prefixDoc + (markdown != null ? markdown : "");
                                        ocrStatusText = phase;
                                        ocrLiveSpeedText = speed;
                                        ocrProgressPct = ovPct;
                                        rawScanMarkdown = fullMd;

                                        final boolean doRender = (now - lastMdRenderMs[0] >= 180L);
                                        if (doRender) lastMdRenderMs[0] = now;
                                        mainHandler.post(() -> {
                                            if (ocrPhaseTv != null) ocrPhaseTv.setText(phase);
                                            if (ocrSpeedTv != null) ocrSpeedTv.setText(speed);
                                            if (ocrProgressBar != null) ocrProgressBar.setProgress(ovPct);
                                            if (doRender && ocrResultBox != null) {
                                                MarkdownRenderer.renderAiMessage(
                                                        MainActivity.this, ocrResultBox,
                                                        fullMd.isEmpty() ? "กำลังวิเคราะห์เลย์เอาต์เอกสาร..." : fullMd,
                                                        true, true);
                                            }
                                        });
                                    }
                                });
                        JSONObject obj = new JSONObject(jsonStr);
                        if (!obj.optBoolean("ok", false)) {
                            throw new IllegalStateException("หน้า " + pageOneBased + ": " + obj.optString("error", "OCR failed"));
                        }
                        String mdText = obj.optString("text", "");
                        int toks = obj.optInt("tokens", 0);
                        totalTokens[0] += toks;
                        if (!mdText.trim().isEmpty()) {
                            combinedDoc.append(pageHeader).append(mdText.trim());
                            rawScanMarkdown = combinedDoc.toString();
                        }
                        if (obj.optBoolean("cancelled", false)) cancelRequested = true;
                    } else {
                        String phaseMsg = (totalPages > 1)
                                ? String.format(Locale.US, "กำลังสแกนหน้า %d/%d...", pageIdxFinal + 1, totalPages)
                                : "กำลังอ่านเอกสาร (OCR-Text)...";
                        final int ovPct = Math.max(10, ((pageIdxFinal + 1) * 90) / totalPages);
                        ocrStatusText = phaseMsg;
                        ocrProgressPct = ovPct;
                        mainHandler.post(() -> {
                            if (ocrPhaseTv != null) ocrPhaseTv.setText(phaseMsg);
                            if (ocrProgressBar != null) ocrProgressBar.setProgress(ovPct);
                        });

                        String jsonStr = QTensorOcrNative.nativeRunTextFile(nativeHandle, targetImageFile.getAbsolutePath());
                        JSONObject obj = new JSONObject(jsonStr);
                        if (!obj.optBoolean("ok", false)) {
                            throw new IllegalStateException("หน้า " + pageOneBased + ": " + obj.optString("error", "OCR failed"));
                        }
                        String md = obj.optString("markdown", "");
                        String txt = obj.optString("text", "");
                        String chosen = !md.trim().isEmpty() ? md : txt;
                        if (!chosen.trim().isEmpty()) {
                            combinedDoc.append(pageHeader).append(chosen.trim());
                            rawScanMarkdown = combinedDoc.toString();
                        }
                        totalLines[0] += obj.optInt("lines", 0);
                    }
                }

                final double sec = (SystemClock.uptimeMillis() - scanStartMs) / 1000.0;
                final String finalMd = combinedDoc.toString().trim();
                rawScanMarkdown = finalMd.isEmpty() ? rawScanMarkdown : finalMd;
                cleanScanText = OcrDocumentExporter.toCleanPlainText(rawScanMarkdown);

                final String layoutTag = (layoutReady && tableReady) ? "🤖 AI+ Table" : (layoutReady ? "🤖 AI Layout" : "Heuristic Layout");
                if (cancelRequested) {
                    finalSummary = String.format(Locale.US, "ยกเลิกแล้ว · %.1fs", sec);
                } else if (activeKind == ModelCatalogManager.ModelKind.HYBRID_FUSION) {
                    finalSummary = String.format(Locale.US, "Hybrid (%s) · %d หน้า · %d บรรทัด · %.1fs",
                            layoutTag, totalPages, totalLines[0], sec);
                } else if (activeKind == ModelCatalogManager.ModelKind.OCR_MARKDOWN) {
                    finalSummary = String.format(Locale.US, "สแกนเสร็จสิ้น (%s) · %d หน้า · %d tok · %.1fs",
                            layoutTag, totalPages, totalTokens[0], sec);
                } else {
                    finalSummary = String.format(Locale.US, "สแกนเสร็จสิ้น (%s) · %d หน้า · %d บรรทัด · %.1fs",
                            layoutTag, totalPages, totalLines[0], sec);
                }

                final String doneStatus = finalSummary;
                final String finishedMd = rawScanMarkdown;
                if (!cancelRequested && !cleanScanText.trim().isEmpty()) {
                    String titleSnap = currentDisplayName.isEmpty() ? "เอกสาร OCR" : currentDisplayName;
                    RecentDocsStore.record(this, titleSnap, "สแกน OCR", null,
                            "text/plain", doneStatus, cleanScanText);
                }
                mainHandler.post(() -> {
                    isOcrRunning = false;
                    ocrProgressPct = cancelRequested ? ocrProgressPct : 100;
                    ocrStatusText = doneStatus;
                    refreshOcrPage();
                    if (!cancelRequested && !finishedMd.trim().isEmpty()) {
                        triggerNlpPostAnalysis(finishedMd, currentNlpGen);
                    }
                });
            } catch (Exception e) {
                mainHandler.post(() -> {
                    isOcrRunning = false;
                    ocrStatusText = "สแกนไม่สำเร็จ: " + e.getMessage();
                    refreshOcrPage();
                    Toast.makeText(this, ocrStatusText, Toast.LENGTH_LONG).show();
                });
            }
        });
    }

    // ---------------- NLP & EXPORT & COPY ----------------
    private void triggerNlpPostAnalysis(final String mdText, final long genId) {
        final long h = nativeHandle;
        if (h == 0L || mdText == null || mdText.trim().isEmpty()) return;
        isNlpRunning = true;
        nlpStatusMsg = "กำลังวิเคราะห์ข้อมูลสำคัญ (OpenThai NLP)...";
        refreshOcrPage();
        nlpExecutor.execute(() -> {
            try {
                String jsonStr = QTensorOcrNative.nativeAnalyzeNlpJson(h, mdText);
                JSONObject obj = new JSONObject(jsonStr);
                if (!obj.optBoolean("ok", false)) {
                    // Self-heal: try installing/loading bundled .qnlp once and retry
                    File nlpFile = catalog.installBundledNlpModel();
                    int rc = QTensorOcrNative.nativeLoadNlp(h, nlpFile.getAbsolutePath());
                    Log.i("QTensorOCR", "Self-heal nativeLoadNlp rc=" + rc + " path=" + nlpFile.getAbsolutePath());
                    jsonStr = QTensorOcrNative.nativeAnalyzeNlpJson(h, mdText);
                    obj = new JSONObject(jsonStr);
                }
                if (!obj.optBoolean("ok", false)) {
                    final String errMsg = obj.optString("error", "unknown");
                    Log.e("QTensorOCR", "NLP failed after retry: " + errMsg);
                    mainHandler.post(() -> {
                        if (genId != nlpScanGen) return;
                        isNlpRunning = false;
                        nlpStatusMsg = "OpenThai NLP ไม่พร้อม: " + errMsg;
                        refreshOcrPage();
                    });
                    return;
                }

                JSONArray arr = obj.optJSONArray("entities");
                final List<NlpEntityItem> parsed = new ArrayList<>();
                if (arr != null) {
                    for (int i = 0; i < arr.length(); i++) {
                        JSONObject eo = arr.optJSONObject(i);
                        if (eo == null) continue;
                        String lbl = eo.optString("label", "");
                        String txt = eo.optString("text", "");
                        if (!lbl.isEmpty() && !txt.isEmpty()) {
                            parsed.add(new NlpEntityItem(lbl, txt));
                        }
                    }
                }
                final String maskedMd = obj.optString("masked_markdown", "");
                final String maskedClean = maskedMd.isEmpty() ? "" : OcrDocumentExporter.toCleanPlainText(maskedMd);
                final String sugName = obj.optString("suggested_name", "");
                Log.i("QTensorOCR", "NLP entities=" + parsed.size() + " ms=" + obj.optDouble("nlp_ms", 0.0));

                mainHandler.post(() -> {
                    if (genId != nlpScanGen) return;
                    isNlpRunning = false;
                    nlpEntities = parsed;
                    maskedScanMarkdown = maskedMd;
                    maskedCleanText = maskedClean;
                    nlpSuggestedName = sugName;
                    nlpStatusMsg = parsed.isEmpty() ? "ไม่พบชื่อบุคคล/องค์กร/วันที่ในเอกสารนี้" : "";
                    refreshOcrPage();
                });
            } catch (Exception e) {
                Log.e("QTensorOCR", "NLP analysis exception", e);
                mainHandler.post(() -> {
                    if (genId != nlpScanGen) return;
                    isNlpRunning = false;
                    nlpStatusMsg = "OpenThai NLP ผิดพลาด: " + e.getMessage();
                    refreshOcrPage();
                });
            }
        });
    }

    private String thaiEntityLabel(String label) {
        switch (label) {
            case "ORGANIZATION": return "องค์กร";
            case "PERSON": return "บุคคล";
            case "LOCATION": return "สถานที่";
            case "DATE": return "วันที่";
            case "MONEY": return "จำนวนเงิน";
            case "PHONE": return "โทร";
            case "ID_NUMBER": return "เลขประจำตัว";
            case "ACCOUNT_NO": return "เลขบัญชี";
            case "EMAIL": return "อีเมล";
            case "ZIP": return "รหัสไปรษณีย์";
            case "TIME": return "เวลา";
            default: return label;
        }
    }

    private int entityAccentColor(String label) {
        switch (label) {
            case "ORGANIZATION": return ACCENT_BLUE;
            case "PERSON": return 0xFF7C3AED;
            case "LOCATION": return ACCENT_EMERALD_DARK;
            case "DATE": return ACCENT_AMBER;
            case "MONEY": return 0xFF0F766E;
            case "PHONE": return 0xFF4338CA;
            case "ID_NUMBER":
            case "ACCOUNT_NO": return 0xFFBE123C;
            case "EMAIL": return 0xFF0369A1;
            default: return TEXT_SECONDARY;
        }
    }

    private String getActiveScanMarkdown() {
        boolean mask = (proManager != null && proManager.isPro() && pdpaMaskEnabled);
        return (mask && !maskedScanMarkdown.isEmpty()) ? maskedScanMarkdown : rawScanMarkdown;
    }

    private String getActiveCleanText() {
        boolean mask = (proManager != null && proManager.isPro() && pdpaMaskEnabled);
        if (mask && !maskedCleanText.isEmpty()) return maskedCleanText;
        return !cleanScanText.isEmpty() ? cleanScanText : rawScanMarkdown;
    }

    private void copyPlainSnippet(String text) {
        if (text == null || text.isEmpty()) return;
        ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
        if (cm != null) {
            cm.setPrimaryClip(ClipData.newPlainText("QDoc NLP", text));
            Toast.makeText(this, "คัดลอกแล้ว: " + text, Toast.LENGTH_SHORT).show();
        }
    }

    private void copyResult() {
        String txt = getActiveCleanText();
        if (txt.isEmpty()) return;
        ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
        if (cm != null) {
            cm.setPrimaryClip(ClipData.newPlainText("QDoc", txt));
            Toast.makeText(this, "คัดลอกข้อความเรียบร้อย", Toast.LENGTH_SHORT).show();
        }
    }

    private String baseExportName() {
        if (nlpSuggestedName != null && !nlpSuggestedName.isEmpty()) {
            return pdpaMaskEnabled ? (nlpSuggestedName + "_pdpa") : nlpSuggestedName;
        }
        if (currentDisplayName == null || currentDisplayName.isEmpty()) return "ocr_result";
        int dot = currentDisplayName.lastIndexOf('.');
        String base = (dot > 0) ? currentDisplayName.substring(0, dot) : currentDisplayName;
        return pdpaMaskEnabled ? (base + "_pdpa") : base;
    }

    private String safeShareBaseName() {
        String name = baseExportName().replaceAll("[/\\\\:*?\"<>|\\r\\n]", "_").trim();
        return name.isEmpty() ? "ocr_result" : name;
    }

    private void showSaveMenu() {
        if (rawScanMarkdown.trim().isEmpty()) return;
        final boolean isProUser = (proManager != null && proManager.isPro());
        final String[] options = new String[]{
                "บันทึกไฟล์ข้อความ (.txt) — ฟรี",
                isProUser ? "บันทึกไฟล์ Word (.docx)" : "🔒 บันทึกไฟล์ Word (.docx) · Pro " + ProEntitlementManager.PRICE_DISPLAY
        };
        new AlertDialog.Builder(this)
                .setTitle("บันทึกผลลัพธ์ OCR")
                .setItems(options, (dialog, which) -> {
                    if (which == 0) {
                        exportTxt();
                    } else {
                        if (!isProUser) {
                            showProPaywall(true, "ส่งออกไฟล์ Word (.docx) พร้อมตารางอัตโนมัติ");
                        } else {
                            exportDocx();
                        }
                    }
                })
                .setNegativeButton("ยกเลิก", null)
                .show();
    }

    private void showShareMenu() {
        if (proManager == null || !proManager.isPro()) {
            showProPaywall(true, "แชร์ไฟล์และข้อความไปยังแอปอื่น");
            return;
        }
        if (rawScanMarkdown.trim().isEmpty()) return;
        final String[] options = new String[]{
                "แชร์ไฟล์ Word (.docx)",
                "แชร์ไฟล์ข้อความ (.txt)",
                "แชร์ข้อความ (Text)"
        };
        new AlertDialog.Builder(this)
                .setTitle("แชร์ผลลัพธ์ OCR")
                .setItems(options, (dialog, which) -> {
                    if (which == 0) {
                        shareAsDocx();
                    } else if (which == 1) {
                        shareAsTxt();
                    } else {
                        shareAsPlainText();
                    }
                })
                .setNegativeButton("ยกเลิก", null)
                .show();
    }

    private void shareAsDocx() {
        final String md = getActiveScanMarkdown();
        if (md.trim().isEmpty()) return;
        executor.execute(() -> {
            try {
                File outFile = new File(OcrShareProvider.getSharedDir(this), safeShareBaseName() + "_ocr.docx");
                try (FileOutputStream out = new FileOutputStream(outFile)) {
                    OcrDocumentExporter.writeDocx(out, md);
                }
                mainHandler.post(() -> launchFileShareIntent(
                        outFile,
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"));
            } catch (Exception e) {
                mainHandler.post(() -> Toast.makeText(this, "แชร์ไฟล์ DOCX ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    private void shareAsTxt() {
        final String txt = getActiveCleanText();
        if (txt.trim().isEmpty()) return;
        executor.execute(() -> {
            try {
                File outFile = new File(OcrShareProvider.getSharedDir(this), safeShareBaseName() + "_ocr.txt");
                try (FileOutputStream out = new FileOutputStream(outFile)) {
                    out.write(txt.getBytes(StandardCharsets.UTF_8));
                    out.flush();
                }
                mainHandler.post(() -> launchFileShareIntent(outFile, "text/plain"));
            } catch (Exception e) {
                mainHandler.post(() -> Toast.makeText(this, "แชร์ไฟล์ TXT ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    private void launchFileShareIntent(File file, String mimeType) {
        if (proManager == null || !proManager.isPro()) {
            ProEntitlementManager.showProUpgradeBottomSheet(
                    this, "โหมดทดลองใช้ไม่สามารถแชร์ไฟล์ได้ อัปเกรดเป็น Pro เพื่อปลดล็อกการแชร์ทุกฟังก์ชัน",
                    this::refreshAll);
            return;
        }
        try {
            Uri uri = OcrShareProvider.getUriForFile(file);
            Intent intent = new Intent(Intent.ACTION_SEND);
            intent.setType(mimeType);
            intent.putExtra(Intent.EXTRA_STREAM, uri);
            intent.putExtra(Intent.EXTRA_SUBJECT, file.getName());
            intent.setClipData(ClipData.newRawUri(file.getName(), uri));
            intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            startActivity(Intent.createChooser(intent, "แชร์ไฟล์ผ่าน..."));
        } catch (Exception e) {
            Toast.makeText(this, "ไม่สามารถเปิดหน้าต่างแชร์ได้: " + e.getMessage(), Toast.LENGTH_LONG).show();
        }
    }

    private void shareAsPlainText() {
        if (proManager == null || !proManager.isPro()) {
            ProEntitlementManager.showProUpgradeBottomSheet(
                    this, "โหมดทดลองใช้ไม่สามารถแชร์ข้อความได้ อัปเกรดเป็น Pro เพื่อปลดล็อกการแชร์ทุกฟังก์ชัน",
                    this::refreshAll);
            return;
        }
        String txt = getActiveCleanText();
        if (txt.trim().isEmpty()) return;
        try {
            Intent intent = new Intent(Intent.ACTION_SEND);
            intent.setType("text/plain");
            intent.putExtra(Intent.EXTRA_SUBJECT, safeShareBaseName());
            intent.putExtra(Intent.EXTRA_TEXT, txt);
            startActivity(Intent.createChooser(intent, "แชร์ข้อความผ่าน..."));
        } catch (Exception e) {
            Toast.makeText(this, "ไม่สามารถแชร์ข้อความได้: " + e.getMessage(), Toast.LENGTH_LONG).show();
        }
    }

    private void exportDocx() {
        if (getActiveScanMarkdown().isEmpty()) return;
        Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("application/vnd.openxmlformats-officedocument.wordprocessingml.document");
        i.putExtra(Intent.EXTRA_TITLE, baseExportName() + "_ocr.docx");
        startActivityForResult(i, REQ_SAVE_DOCX);
    }

    private void exportTxt() {
        String txt = getActiveCleanText();
        if (txt.isEmpty()) return;
        Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("text/plain");
        i.putExtra(Intent.EXTRA_TITLE, baseExportName() + "_ocr.txt");
        startActivityForResult(i, REQ_SAVE_TXT);
    }

    private void writeExportedDocx(Uri uri) {
        final String md = getActiveScanMarkdown();
        executor.execute(() -> {
            try (OutputStream out = getContentResolver().openOutputStream(uri)) {
                OcrDocumentExporter.writeDocx(out, md);
                mainHandler.post(() -> Toast.makeText(this, "บันทึกไฟล์ DOCX สำเร็จ", Toast.LENGTH_SHORT).show());
            } catch (Exception e) {
                mainHandler.post(() -> Toast.makeText(this, "บันทึก DOCX ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    private void writeExportedTxt(Uri uri) {
        final String txt = getActiveCleanText();
        executor.execute(() -> {
            try (OutputStream out = getContentResolver().openOutputStream(uri)) {
                if (out != null) {
                    out.write(txt.getBytes(StandardCharsets.UTF_8));
                    out.flush();
                }
                mainHandler.post(() -> Toast.makeText(this, "บันทึกไฟล์ TXT สำเร็จ", Toast.LENGTH_SHORT).show());
            } catch (Exception e) {
                mainHandler.post(() -> Toast.makeText(this, "บันทึก TXT ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    // ---------------- MINIMAL DOCUMENT UTILITIES (IMAGE -> PDF, PDF -> DOCX) ----------------
    private void openImageToPdfTool() {
        Intent i = new Intent(this, ImageToPdfActivity.class);
        startActivityForResult(i, REQ_IMAGE_TO_PDF);
    }

    private void openPdfTools(int initialTab) {
        Intent i = new Intent(this, PdfToolsActivity.class);
        i.putExtra(PdfToolsActivity.EXTRA_INITIAL_TAB, initialTab);
        startActivityForResult(i, REQ_IMAGE_TO_PDF);
    }

    private void openPdfToImagesTool() {
        startActivityForResult(new Intent(this, PdfToImagesActivity.class), REQ_IMAGE_TO_PDF);
    }

    private void openPdfOrganizeTool() {
        startActivityForResult(new Intent(this, PdfOrganizeActivity.class), REQ_IMAGE_TO_PDF);
    }

    private void openPdfSignTool() {
        startActivityForResult(new Intent(this, PdfSignWatermarkActivity.class), REQ_IMAGE_TO_PDF);
    }

    private void openIdCardScanTool() {
        startActivityForResult(new Intent(this, IdCardScanActivity.class), REQ_IMAGE_TO_PDF);
    }

    private void openRecentDocsTool() {
        startActivityForResult(new Intent(this, RecentDocsActivity.class), REQ_IMAGE_TO_PDF);
    }

    private void openPdfProtectTool() {
        startActivityForResult(new Intent(this, PdfProtectActivity.class), REQ_IMAGE_TO_PDF);
    }

    private void openPdpaRedactTool() {
        startActivityForResult(new Intent(this, PdpaRedactActivity.class), REQ_IMAGE_TO_PDF);
    }

    private void pickDocForExcel() {
        if (loadedKind == null || nativeHandle == 0) {
            Toast.makeText(this, "กรุณารอหรือโหลดโมเดล OCR ก่อนแปลงตารางเป็น Excel", Toast.LENGTH_SHORT).show();
            showCatalog(true);
            return;
        }
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("*/*");
        i.putExtra(Intent.EXTRA_MIME_TYPES, new String[]{"image/*", "application/pdf"});
        startActivityForResult(i, REQ_PICK_FOR_EXCEL);
    }

    private void handlePickedForExcel(Uri uri, String name) {
        if (loadedKind == null || nativeHandle == 0 || isOcrRunning) return;
        String mime = getContentResolver().getType(uri);
        boolean pickedPdf = (mime != null && mime.toLowerCase(Locale.US).contains("pdf"))
                || name.toLowerCase(Locale.US).endsWith(".pdf");

        isOcrRunning = true;
        final AtomicBoolean cancelled = new AtomicBoolean(false);
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(20), dp(14), dp(20), dp(8));

        ProgressBar pb = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        pb.setMax(100);
        pb.setProgress(3);
        LinearLayout.LayoutParams pbLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(8));
        pbLp.bottomMargin = dp(10);
        pb.setLayoutParams(pbLp);
        box.addView(pb);

        TextView statusTv = new TextView(this);
        statusTv.setText("กำลังเตรียมไฟล์สำหรับถอดตาราง...");
        statusTv.setTextColor(TEXT_PRIMARY);
        statusTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13f);
        box.addView(statusTv);

        AlertDialog progDlg = new AlertDialog.Builder(this)
                .setTitle("กำลังแปลง ตาราง → Excel")
                .setView(box)
                .setCancelable(false)
                .setNegativeButton("ยกเลิก", (d, w) -> {
                    cancelled.set(true);
                    cancelRequested = true;
                    statusTv.setText("กำลังยกเลิก...");
                })
                .create();
        progDlg.show();

        executor.execute(() -> {
            try {
                QTensorOcrNative.nativeSetQualityMode(nativeHandle, detailedMode);
                StringBuilder combinedMd = new StringBuilder();
                int totalPages = 1;
                if (pickedPdf) {
                    File pdfFile = new File(getCacheDir(), "excel_input.pdf");
                    copyUriToFile(uri, pdfFile);
                    try (ParcelFileDescriptor pfd = ParcelFileDescriptor.open(pdfFile, ParcelFileDescriptor.MODE_READ_ONLY);
                         PdfRenderer renderer = new PdfRenderer(pfd)) {
                        totalPages = Math.max(1, renderer.getPageCount());
                    }
                    File tmpJpg = new File(getCacheDir(), "excel_page.jpg");
                    final int renderLong = detailedMode ? 2480 : 2048;
                    for (int idx = 0; idx < totalPages; idx++) {
                        if (cancelled.get()) break;
                        final int pNum = idx + 1;
                        final int totFinal = totalPages;
                        final int idxFinal = idx;
                        mainHandler.post(() -> statusTv.setText(
                                String.format(Locale.US, "กำลังอ่านตารางหน้า %d / %d...", pNum, totFinal)));
                        try (ParcelFileDescriptor pfd = ParcelFileDescriptor.open(pdfFile, ParcelFileDescriptor.MODE_READ_ONLY);
                             PdfRenderer renderer = new PdfRenderer(pfd);
                             PdfRenderer.Page page = renderer.openPage(idx)) {
                            float rScale = (float) renderLong / Math.max(1, Math.max(page.getWidth(), page.getHeight()));
                            int rw = Math.max(64, Math.round(page.getWidth() * rScale));
                            int rh = Math.max(64, Math.round(page.getHeight() * rScale));
                            Bitmap bmp = Bitmap.createBitmap(rw, rh, Bitmap.Config.ARGB_8888);
                            bmp.eraseColor(Color.WHITE);
                            page.render(bmp, null, null, PdfRenderer.Page.RENDER_MODE_FOR_PRINT);
                            try (FileOutputStream fos = new FileOutputStream(tmpJpg)) {
                                bmp.compress(Bitmap.CompressFormat.JPEG, 94, fos);
                            }
                            bmp.recycle();
                        }
                        if (cancelled.get()) break;
                        String jsonStr = QTensorOcrNative.nativeRunHybridStream(
                                nativeHandle, tmpJpg.getAbsolutePath(), 0, 2048,
                                new QTensorOcrNative.StreamCallback() {
                                    @Override
                                    public void onProgress(int pct, String phase) {
                                        int ov = Math.max(1, Math.min(99, (idxFinal * 100 + pct) / totFinal));
                                        mainHandler.post(() -> pb.setProgress(ov));
                                    }
                                    @Override public void onPartialMarkdown(int tokens, String markdown) {}
                                });
                        JSONObject obj = new JSONObject(jsonStr);
                        if (!obj.optBoolean("ok", false)) {
                            throw new IllegalStateException("หน้า " + pNum + ": " + obj.optString("error", "OCR failed"));
                        }
                        if (combinedMd.length() > 0) combinedMd.append("\n\n");
                        combinedMd.append(obj.optString("text", "").trim());
                    }
                } else {
                    File imgFile = new File(getCacheDir(), "excel_input.jpg");
                    Bitmap bmp = PdfImageBuilder.decodeOrientedBitmap(this, uri, detailedMode ? 2480 : 2048, 0);
                    try (FileOutputStream fos = new FileOutputStream(imgFile)) {
                        bmp.compress(Bitmap.CompressFormat.JPEG, 94, fos);
                    }
                    bmp.recycle();
                    String jsonStr = QTensorOcrNative.nativeRunHybridStream(
                            nativeHandle, imgFile.getAbsolutePath(), 0, 2048,
                            new QTensorOcrNative.StreamCallback() {
                                @Override
                                public void onProgress(int pct, String phase) {
                                    mainHandler.post(() -> {
                                        pb.setProgress(pct);
                                        if (phase != null) statusTv.setText(phase);
                                    });
                                }
                                @Override public void onPartialMarkdown(int tokens, String markdown) {}
                            });
                    JSONObject obj = new JSONObject(jsonStr);
                    if (!obj.optBoolean("ok", false)) {
                        throw new IllegalStateException(obj.optString("error", "OCR failed"));
                    }
                    combinedMd.append(obj.optString("text", "").trim());
                }

                if (cancelled.get()) {
                    mainHandler.post(() -> {
                        isOcrRunning = false;
                        cancelRequested = false;
                        progDlg.dismiss();
                    });
                    return;
                }

                int dot = name.lastIndexOf('.');
                String base = (dot > 0 ? name.substring(0, dot) : name)
                        .replaceAll("[/\\\\:*?\"<>|\\r\\n]", "_").trim();
                if (base.isEmpty()) base = "table";
                File outXlsx = new File(OcrShareProvider.getSharedDir(this), base + "_table.xlsx");
                final String finalMd = combinedMd.toString();
                try (FileOutputStream out = new FileOutputStream(outXlsx)) {
                    OcrExcelExporter.writeXlsx(out, finalMd);
                }
                RecentDocsStore.record(this, outXlsx.getName(), "ตาราง → Excel", outXlsx,
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        totalPages + " หน้า · .xlsx", OcrDocumentExporter.toCleanPlainText(finalMd));

                final int finalPages = totalPages;
                mainHandler.post(() -> {
                    isOcrRunning = false;
                    cancelRequested = false;
                    progDlg.dismiss();
                    lastConvertedXlsxFile = outXlsx;
                    showConvertedXlsxDoneDialog(outXlsx, finalPages, name, finalMd);
                });
            } catch (Exception e) {
                mainHandler.post(() -> {
                    isOcrRunning = false;
                    cancelRequested = false;
                    progDlg.dismiss();
                    Toast.makeText(this, "แปลงตาราง → Excel ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show();
                });
            }
        });
    }

    private void showConvertedXlsxDoneDialog(File xlsxFile, int pageCount, String srcName, String combinedMd) {
        showConversionDoneDialog(
                "แปลงตาราง → Excel สำเร็จ",
                xlsxFile,
                pageCount,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                "ดูตาราง",
                R.drawable.ic_fullscreen,
                this::launchSaveConvertedXlsx,
                () -> {
                    mainTabIndex = 0;
                    currentDisplayName = srcName;
                    rawScanMarkdown = combinedMd;
                    cleanScanText = OcrDocumentExporter.toCleanPlainText(combinedMd);
                    refreshOcrPage();
                });
    }

    private void launchSaveConvertedXlsx() {
        if (lastConvertedXlsxFile == null || !lastConvertedXlsxFile.exists()) return;
        if (!ProEntitlementManager.isPro(this)) {
            ProEntitlementManager.showProUpgradeBottomSheet(
                    this,
                    "บันทึกไฟล์ Excel (.xlsx) สำหรับผู้ใช้ Pro (โหมดทดลองใช้สามารถกดดูตารางได้)",
                    this::refreshAll);
            return;
        }
        Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet");
        i.putExtra(Intent.EXTRA_TITLE, lastConvertedXlsxFile.getName());
        startActivityForResult(i, REQ_SAVE_CONVERTED_XLSX);
    }

    private void writeConvertedXlsxToUri(Uri dstUri) {
        if (lastConvertedXlsxFile == null || !lastConvertedXlsxFile.exists()) return;
        final File src = lastConvertedXlsxFile;
        executor.execute(() -> {
            try (InputStream in = new FileInputStream(src);
                 OutputStream out = getContentResolver().openOutputStream(dstUri)) {
                if (out == null) throw new IllegalStateException("Cannot open destination");
                byte[] buf = new byte[65536];
                int n;
                while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                out.flush();
                mainHandler.post(() -> Toast.makeText(this, "บันทึกไฟล์ Excel สำเร็จ", Toast.LENGTH_SHORT).show());
            } catch (Exception e) {
                mainHandler.post(() -> Toast.makeText(this, "บันทึก Excel ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    private void pickPdfForDocx() {
        if (loadedKind == null || nativeHandle == 0) {
            Toast.makeText(this, "กรุณารอหรือโหลดโมเดล OCR ก่อนแปลง PDF เป็น DOCX", Toast.LENGTH_SHORT).show();
            showCatalog(true);
            return;
        }
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("application/pdf");
        startActivityForResult(i, REQ_PICK_PDF_FOR_DOCX);
    }

    private void handlePickedPdfForDocx(Uri uri, String name) {
        executor.execute(() -> {
            try {
                File pdfFile = new File(getCacheDir(), "pdf_to_docx_input.pdf");
                copyUriToFile(uri, pdfFile);
                int totalPages;
                try (ParcelFileDescriptor pfd = ParcelFileDescriptor.open(pdfFile, ParcelFileDescriptor.MODE_READ_ONLY);
                     PdfRenderer renderer = new PdfRenderer(pfd)) {
                    totalPages = renderer.getPageCount();
                }
                if (totalPages <= 0) {
                    throw new IllegalStateException("ไฟล์ PDF ไม่มีหน้าเอกสาร");
                }
                mainHandler.post(() -> showPdfToDocxRangeDialog(pdfFile, name, totalPages));
            } catch (Exception e) {
                mainHandler.post(() -> Toast.makeText(this, "เปิด PDF ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    private void showPdfToDocxRangeDialog(File pdfFile, String name, int totalPages) {
        final boolean isProUser = ProEntitlementManager.isPro(this);
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(20), dp(12), dp(20), dp(4));

        TextView infoTv = new TextView(this);
        infoTv.setText(String.format(Locale.US, "%s · %d หน้า", name, totalPages));
        infoTv.setTextColor(TEXT_SECONDARY);
        infoTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13f);
        infoTv.setPadding(0, 0, 0, dp(10));
        box.addView(infoTv);

        TextView hintTv = new TextView(this);
        hintTv.setText((!isProUser && totalPages > 1)
                ? "โหมดทดลองใช้แปลงได้ครั้งละ 1 หน้า (Pro แปลงได้ทุกหน้า เช่น 1-" + totalPages + ")"
                : "ระบุช่วงหน้าที่ต้องการแปลง (เช่น 1-" + totalPages + " หรือ 1,3,5)");
        hintTv.setTextColor(TEXT_PRIMARY);
        hintTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
        hintTv.setPadding(0, 0, 0, dp(6));
        box.addView(hintTv);

        EditText rangeEt = new EditText(this);
        rangeEt.setSingleLine(true);
        rangeEt.setText((totalPages == 1 || !isProUser) ? "1" : ("1-" + totalPages));
        rangeEt.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14f);
        box.addView(rangeEt);

        new AlertDialog.Builder(this)
                .setTitle("แปลง PDF → DOCX")
                .setView(box)
                .setNegativeButton("ยกเลิก", null)
                .setPositiveButton("แปลงเป็น DOCX", (d, w) -> {
                    List<Integer> pages = parsePdfPageRange(rangeEt.getText().toString(), totalPages);
                    if (pages.isEmpty()) {
                        Toast.makeText(this, "ช่วงหน้าไม่ถูกต้อง", Toast.LENGTH_SHORT).show();
                        return;
                    }
                    if (pages.size() > 1 && !ProEntitlementManager.isPro(this)) {
                        ProEntitlementManager.showProUpgradeBottomSheet(
                                this,
                                "แปลง PDF → DOCX หลายหน้าพร้อมกันสำหรับผู้ใช้ Pro (โหมดทดลองใช้แปลงได้ครั้งละ 1 หน้า)",
                                this::refreshAll);
                        return;
                    }
                    runPdfToDocxConversion(pdfFile, name, pages);
                })
                .show();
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

    private void runPdfToDocxConversion(File pdfFile, String name, List<Integer> pages) {
        if (loadedKind == null || nativeHandle == 0 || isOcrRunning) return;
        isOcrRunning = true;
        final AtomicBoolean cancelled = new AtomicBoolean(false);
        final int totalPages = pages.size();

        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(20), dp(14), dp(20), dp(8));

        ProgressBar pb = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        pb.setMax(100);
        pb.setProgress(2);
        LinearLayout.LayoutParams pbLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(8));
        pbLp.bottomMargin = dp(10);
        pb.setLayoutParams(pbLp);
        box.addView(pb);

        TextView statusTv = new TextView(this);
        statusTv.setText(String.format(Locale.US, "กำลังเตรียมหน้า 1 / %d...", totalPages));
        statusTv.setTextColor(TEXT_PRIMARY);
        statusTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13f);
        box.addView(statusTv);

        AlertDialog progDlg = new AlertDialog.Builder(this)
                .setTitle("กำลังแปลง PDF → DOCX")
                .setView(box)
                .setCancelable(false)
                .setNegativeButton("ยกเลิก", (d, w) -> {
                    cancelled.set(true);
                    cancelRequested = true;
                    statusTv.setText("กำลังยกเลิก...");
                })
                .create();
        progDlg.show();

        executor.execute(() -> {
            final List<String> pageMarkdowns = new ArrayList<>(totalPages);
            final StringBuilder combinedMd = new StringBuilder();
            try {
                QTensorOcrNative.nativeSetQualityMode(nativeHandle, detailedMode);
                File tmpPageJpg = new File(getCacheDir(), "pdf_to_docx_page.jpg");
                final int renderLong = detailedMode ? 2480 : 2048;

                for (int idx = 0; idx < totalPages; idx++) {
                    if (cancelled.get()) break;
                    final int pageOneBased = pages.get(idx);
                    final int pageIdxFinal = idx;
                    mainHandler.post(() -> {
                        statusTv.setText(String.format(Locale.US, "กำลังเรนเดอร์หน้า %d (%d / %d)...",
                                pageOneBased, pageIdxFinal + 1, totalPages));
                        pb.setProgress(Math.max(2, (pageIdxFinal * 100) / totalPages));
                    });

                    try (ParcelFileDescriptor pfd = ParcelFileDescriptor.open(pdfFile, ParcelFileDescriptor.MODE_READ_ONLY);
                         PdfRenderer renderer = new PdfRenderer(pfd);
                         PdfRenderer.Page page = renderer.openPage(pageOneBased - 1)) {
                        float rScale = (float) renderLong / Math.max(1, Math.max(page.getWidth(), page.getHeight()));
                        int rw = Math.max(64, Math.round(page.getWidth() * rScale));
                        int rh = Math.max(64, Math.round(page.getHeight() * rScale));
                        Bitmap bmp = Bitmap.createBitmap(rw, rh, Bitmap.Config.ARGB_8888);
                        bmp.eraseColor(Color.WHITE);
                        page.render(bmp, null, null, PdfRenderer.Page.RENDER_MODE_FOR_PRINT);
                        try (FileOutputStream fos = new FileOutputStream(tmpPageJpg)) {
                            bmp.compress(Bitmap.CompressFormat.JPEG, 94, fos);
                        }
                        bmp.recycle();
                    }

                    if (cancelled.get()) break;
                    String jsonStr = QTensorOcrNative.nativeRunHybridStream(
                            nativeHandle, tmpPageJpg.getAbsolutePath(), 0, 2048,
                            new QTensorOcrNative.StreamCallback() {
                                @Override
                                public void onProgress(int pct, String phase) {
                                    int ov = Math.max(1, Math.min(99, (pageIdxFinal * 100 + pct) / totalPages));
                                    mainHandler.post(() -> {
                                        pb.setProgress(ov);
                                        statusTv.setText(String.format(Locale.US, "หน้า %d (%d/%d): %s",
                                                pageOneBased, pageIdxFinal + 1, totalPages,
                                                phase != null ? phase : "กำลังประมวลผล..."));
                                    });
                                }

                                @Override
                                public void onPartialMarkdown(int tokens, String markdown) {}
                            });
                    JSONObject obj = new JSONObject(jsonStr);
                    if (!obj.optBoolean("ok", false)) {
                        throw new IllegalStateException("หน้า " + pageOneBased + ": " + obj.optString("error", "OCR failed"));
                    }
                    String pageMd = obj.optString("text", "").trim();
                    pageMarkdowns.add(pageMd);
                    if (combinedMd.length() > 0) combinedMd.append("\n\n<!-- PAGE_BREAK -->\n\n");
                    if (totalPages > 1) {
                        combinedMd.append("## หน้า ").append(pageOneBased).append(" / ").append(totalPages).append("\n\n");
                    }
                    combinedMd.append(pageMd);
                }

                if (cancelled.get()) {
                    mainHandler.post(() -> {
                        isOcrRunning = false;
                        cancelRequested = false;
                        progDlg.dismiss();
                        Toast.makeText(this, "ยกเลิกการแปลงแล้ว", Toast.LENGTH_SHORT).show();
                    });
                    return;
                }

                int dot = name.lastIndexOf('.');
                String base = (dot > 0 ? name.substring(0, dot) : name)
                        .replaceAll("[/\\\\:*?\"<>|\\r\\n]", "_").trim();
                if (base.isEmpty()) base = "document";
                File outDocx = new File(OcrShareProvider.getSharedDir(this), base + "_converted.docx");
                try (FileOutputStream out = new FileOutputStream(outDocx)) {
                    OcrDocumentExporter.writeMultiPageDocx(out, pageMarkdowns);
                }

                final String finalMd = combinedMd.toString();
                RecentDocsStore.record(this, outDocx.getName(), "PDF → DOCX", outDocx,
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        totalPages + " หน้า · .docx", OcrDocumentExporter.toCleanPlainText(finalMd));
                mainHandler.post(() -> {
                    isOcrRunning = false;
                    cancelRequested = false;
                    progDlg.dismiss();
                    lastConvertedDocxFile = outDocx;
                    showConvertedDocxDoneDialog(outDocx, totalPages, name, finalMd);
                });
            } catch (Exception e) {
                mainHandler.post(() -> {
                    isOcrRunning = false;
                    cancelRequested = false;
                    progDlg.dismiss();
                    Toast.makeText(this, "แปลง PDF → DOCX ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show();
                });
            }
        });
    }

    private void showConversionDoneDialog(String heading, File outFile, int pageCount,
                                          String shareMime, String thirdLabel, int thirdIconRes,
                                          Runnable onSave, Runnable onThird) {
        double kb = outFile.length() / 1024.0;
        LinearLayout body = new LinearLayout(this);
        body.setOrientation(LinearLayout.VERTICAL);
        body.setPadding(dp(18), dp(18), dp(18), dp(14));
        body.setBackground(LiquidGlass.surface(this, 18, true, 0, false));

        LinearLayout topRow = new LinearLayout(this);
        topRow.setOrientation(LinearLayout.HORIZONTAL);
        topRow.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams trLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        trLp.bottomMargin = dp(10);
        topRow.setLayoutParams(trLp);

        FrameLayout checkWell = LiquidGlass.iconWell(this, R.drawable.ic_lg_check, 38, 19, ACCENT_EMERALD, true);
        LinearLayout.LayoutParams cwLp = new LinearLayout.LayoutParams(dp(38), dp(38));
        cwLp.rightMargin = dp(10);
        checkWell.setLayoutParams(cwLp);
        topRow.addView(checkWell);

        LinearLayout titleCol = new LinearLayout(this);
        titleCol.setOrientation(LinearLayout.VERTICAL);
        titleCol.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        TextView titleTv = new TextView(this);
        titleTv.setText(heading);
        titleTv.setTextColor(TEXT_PRIMARY);
        titleTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 15f);
        titleTv.setTypeface(Typeface.DEFAULT_BOLD);
        titleCol.addView(titleTv);

        TextView metaTv = new TextView(this);
        metaTv.setText(String.format(Locale.US, "%s · %d หน้า · %.1f KB", outFile.getName(), pageCount, kb));
        metaTv.setTextColor(TEXT_SECONDARY);
        metaTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
        metaTv.setSingleLine(true);
        metaTv.setEllipsize(TextUtils.TruncateAt.MIDDLE);
        titleCol.addView(metaTv);

        topRow.addView(titleCol);
        body.addView(topRow);

        final AlertDialog[] dlgRef = new AlertDialog[1];
        LinearLayout actRow = LiquidGlass.buildResultActionRow(
                this,
                v -> {
                    if (dlgRef[0] != null) dlgRef[0].dismiss();
                    onSave.run();
                },
                v -> launchFileShareIntent(outFile, shareMime),
                thirdLabel,
                thirdIconRes,
                v -> {
                    if (dlgRef[0] != null) dlgRef[0].dismiss();
                    onThird.run();
                });
        LinearLayout.LayoutParams arLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        arLp.bottomMargin = dp(8);
        actRow.setLayoutParams(arLp);
        body.addView(actRow);

        TextView closeTv = new TextView(this);
        closeTv.setText("ปิด");
        closeTv.setTextColor(TEXT_SECONDARY);
        closeTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
        closeTv.setTypeface(Typeface.DEFAULT_BOLD);
        closeTv.setGravity(Gravity.CENTER);
        closeTv.setPadding(0, dp(8), 0, dp(2));
        closeTv.setOnClickListener(v -> {
            if (dlgRef[0] != null) dlgRef[0].dismiss();
        });
        body.addView(closeTv);

        FrameLayout sheetWrap = new FrameLayout(this);
        sheetWrap.setPadding(dp(12), dp(8), dp(12), dp(14));
        sheetWrap.addView(body);

        AlertDialog dlg = new AlertDialog.Builder(this).setView(sheetWrap).create();
        dlgRef[0] = dlg;
        dlg.show();
        if (dlg.getWindow() != null) {
            android.view.Window win = dlg.getWindow();
            win.setBackgroundDrawableResource(android.R.color.transparent);
            win.setGravity(Gravity.BOTTOM);
            win.setLayout(android.view.WindowManager.LayoutParams.MATCH_PARENT,
                    android.view.WindowManager.LayoutParams.WRAP_CONTENT);
        }
    }

    private void showConvertedDocxDoneDialog(File docxFile, int pageCount, String pdfName, String combinedMd) {
        showConversionDoneDialog(
                "แปลง PDF → DOCX สำเร็จ",
                docxFile,
                pageCount,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "ดูผลลัพธ์",
                R.drawable.ic_fullscreen,
                this::launchSaveConvertedDocx,
                () -> {
                    mainTabIndex = 0;
                    currentDisplayName = pdfName;
                    rawScanMarkdown = combinedMd;
                    cleanScanText = OcrDocumentExporter.toCleanPlainText(combinedMd);
                    refreshOcrPage();
                });
    }

    private void launchSaveConvertedDocx() {
        if (lastConvertedDocxFile == null || !lastConvertedDocxFile.exists()) return;
        Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("application/vnd.openxmlformats-officedocument.wordprocessingml.document");
        i.putExtra(Intent.EXTRA_TITLE, lastConvertedDocxFile.getName());
        startActivityForResult(i, REQ_SAVE_CONVERTED_DOCX);
    }

    private void writeConvertedDocxToUri(Uri dstUri) {
        if (lastConvertedDocxFile == null || !lastConvertedDocxFile.exists()) return;
        final File src = lastConvertedDocxFile;
        executor.execute(() -> {
            try (InputStream in = new FileInputStream(src);
                 OutputStream out = getContentResolver().openOutputStream(dstUri)) {
                if (out == null) throw new IllegalStateException("Cannot open destination");
                byte[] buf = new byte[65536];
                int n;
                while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                out.flush();
                mainHandler.post(() -> Toast.makeText(this, "บันทึกไฟล์ DOCX สำเร็จ", Toast.LENGTH_SHORT).show());
            } catch (Exception e) {
                mainHandler.post(() -> Toast.makeText(this, "บันทึก DOCX ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    private void pickDocxForPdf() {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("*/*");
        i.putExtra(Intent.EXTRA_MIME_TYPES, new String[]{
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "application/msword",
                "application/octet-stream"
        });
        startActivityForResult(i, REQ_PICK_DOCX_FOR_PDF);
    }

    private void handlePickedDocxForPdf(Uri uri, String name) {
        String lower = (name != null) ? name.toLowerCase(Locale.US) : "";
        if (!lower.endsWith(".docx") && !lower.isEmpty()) {
            String mime = getContentResolver().getType(uri);
            if (mime != null && !mime.contains("wordprocessingml") && !mime.contains("octet-stream")) {
                Toast.makeText(this, "กรุณาเลือกไฟล์ .docx", Toast.LENGTH_SHORT).show();
                return;
            }
        }

        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(20), dp(14), dp(20), dp(14));
        ProgressBar pb = new ProgressBar(this);
        box.addView(pb);
        TextView tv = new TextView(this);
        tv.setText("กำลังแปลง " + name + " เป็น PDF...");
        tv.setGravity(Gravity.CENTER);
        tv.setPadding(0, dp(8), 0, 0);
        box.addView(tv);

        AlertDialog progDlg = new AlertDialog.Builder(this)
                .setTitle("กำลังแปลง DOCX → PDF")
                .setView(box)
                .setCancelable(false)
                .create();
        progDlg.show();

        executor.execute(() -> {
            try {
                int dot = name.lastIndexOf('.');
                String base = (dot > 0 ? name.substring(0, dot) : name)
                        .replaceAll("[/\\\\:*?\"<>|\\r\\n]", "_").trim();
                if (base.isEmpty()) base = "document";
                File outPdf = new File(OcrShareProvider.getSharedDir(this), base + ".pdf");
                int pageCount;
                try (InputStream in = getContentResolver().openInputStream(uri)) {
                    pageCount = DocxToPdfConverter.convert(in, outPdf);
                }
                RecentDocsStore.record(this, outPdf.getName(), "DOCX → PDF", outPdf,
                        "application/pdf", pageCount + " หน้า · " + name, "");
                mainHandler.post(() -> {
                    progDlg.dismiss();
                    lastConvertedPdfFile = outPdf;
                    showConvertedPdfDoneDialog(outPdf, pageCount);
                });
            } catch (Exception e) {
                mainHandler.post(() -> {
                    progDlg.dismiss();
                    Toast.makeText(this, "แปลง DOCX → PDF ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show();
                });
            }
        });
    }

    private void showConvertedPdfDoneDialog(File pdfFile, int pageCount) {
        showConversionDoneDialog(
                "แปลง DOCX → PDF สำเร็จ",
                pdfFile,
                pageCount,
                "application/pdf",
                null,
                0,
                this::launchSaveConvertedPdf,
                null);
    }

    private void launchSaveConvertedPdf() {
        if (lastConvertedPdfFile == null || !lastConvertedPdfFile.exists()) return;
        Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("application/pdf");
        i.putExtra(Intent.EXTRA_TITLE, lastConvertedPdfFile.getName());
        startActivityForResult(i, REQ_SAVE_CONVERTED_PDF);
    }

    private void writeConvertedPdfToUri(Uri dstUri) {
        if (lastConvertedPdfFile == null || !lastConvertedPdfFile.exists()) return;
        final File src = lastConvertedPdfFile;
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
}
