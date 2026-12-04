package com.qtensor.ocr;

import android.app.Activity;
import android.content.ClipData;
import android.content.ContentValues;
import android.content.Intent;
import android.database.Cursor;
import android.graphics.Bitmap;
import android.graphics.Color;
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
 * Single-purpose PDF -> Images (JPG / PNG) converter.
 * Saves all rendered images cleanly to Gallery (MediaStore), Shares multiple images, or opens first image in OCR.
 */
public class PdfToImagesActivity extends Activity {

    public static final String EXTRA_OCR_IMAGE_PATH = "extra_ocr_image_path";

    private static final int REQ_PICK_PDF = 701;

    private static final int TEXT_PRIMARY = 0xFF0F172A;
    private static final int TEXT_SECONDARY = 0xFF64748B;
    private static final int ACCENT_BLUE = 0xFF2563EB;
    private static final int ACCENT_EMERALD = 0xFF059669;
    private static final int ACCENT_INDIGO = 0xFF4F46E5;
    private static final int BG_SOFT = 0xFFF1F5F9;

    private File sourcePdfFile = null;
    private String sourcePdfName = "";
    private int sourcePageCount = 0;

    private boolean allPages = true;
    private String customRange = "";
    private boolean formatPng = false; // false=JPG, true=PNG
    private boolean highRes = false;   // false=1600px, true=2400px

    private boolean isProcessing = false;
    private int progDone = 0;
    private int progTotal = 0;
    private final List<File> generatedImages = new ArrayList<>();

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private final Handler mainHandler = new Handler(Looper.getMainLooper());

    private LinearLayout contentContainer;
    private LinearLayout bottomDock;
    private EditText rangeEtRef = null;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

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
        titleTv.setText("PDF → รูปภาพ");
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
        okTitle.setText("แปลง PDF เป็นรูปภาพสำเร็จ");
        okTitle.setTextColor(ACCENT_EMERALD);
        okTitle.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14.5f);
        okTitle.setTypeface(Typeface.DEFAULT_BOLD);
        titleCol.addView(okTitle);

        long totalBytes = 0;
        for (File f : generatedImages) totalBytes += f.length();
        TextView okInfo = new TextView(this);
        okInfo.setText(String.format(Locale.US, "สร้าง %d รูป (%s) · %.2f MB",
                generatedImages.size(), formatPng ? "PNG" : "JPG", totalBytes / (1024.0 * 1024.0)));
        okInfo.setTextColor(TEXT_SECONDARY);
        okInfo.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
        okInfo.setPadding(0, dp(2), 0, 0);
        titleCol.addView(okInfo);
        headerRow.addView(titleCol);

        headerRow.addView(makeVectorSquare(R.drawable.ic_close, BG_SOFT, TEXT_SECONDARY, true, v -> {
            generatedImages.clear();
            renderUi();
        }));

        LinearLayout.LayoutParams hrLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        hrLp.bottomMargin = dp(12);
        headerRow.setLayoutParams(hrLp);
        doneCard.addView(headerRow);

        LinearLayout actRow = new LinearLayout(this);
        actRow.setOrientation(LinearLayout.HORIZONTAL);
        actRow.setGravity(Gravity.CENTER_VERTICAL);

        LinearLayout saveGalleryBtn = LiquidGlass.vectorActionPill(
                this, R.drawable.ic_save, "ลงคลังภาพ", 0xFF10B981, Color.WHITE, v -> saveAllToGallery());
        saveGalleryBtn.setLayoutParams(new LinearLayout.LayoutParams(0, dp(42), 1f));
        actRow.addView(saveGalleryBtn);

        View g = new View(this);
        g.setLayoutParams(new LinearLayout.LayoutParams(dp(8), 1));
        actRow.addView(g);

        LinearLayout shareBtn = LiquidGlass.vectorActionPill(
                this, R.drawable.ic_share, "แชร์รูป", ACCENT_INDIGO, Color.WHITE, v -> shareAllImages());
        shareBtn.setLayoutParams(new LinearLayout.LayoutParams(0, dp(42), 1f));
        actRow.addView(shareBtn);

        doneCard.addView(actRow);
        return doneCard;
    }

    private void renderUi() {
        if (rangeEtRef != null) {
            customRange = rangeEtRef.getText().toString();
        }
        rangeEtRef = null;
        contentContainer.removeAllViews();
        bottomDock.removeAllViews();

        if (sourcePdfFile == null) {
            LinearLayout empty = makeCardBox();
            empty.setGravity(Gravity.CENTER_HORIZONTAL);
            empty.setPadding(dp(18), dp(26), dp(18), dp(22));

            FrameLayout well = LiquidGlass.iconWell(this, R.drawable.ic_lg_pdf_img, 48, 24, ACCENT_BLUE, true);
            LinearLayout.LayoutParams wLp = new LinearLayout.LayoutParams(dp(48), dp(48));
            wLp.bottomMargin = dp(12);
            well.setLayoutParams(wLp);
            empty.addView(well);

            TextView t = new TextView(this);
            t.setText("แปลงไฟล์ PDF เป็นรูปภาพ");
            t.setTextColor(TEXT_PRIMARY);
            t.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 16f);
            t.setTypeface(Typeface.DEFAULT_BOLD);
            empty.addView(t);

            TextView s = new TextView(this);
            s.setText("ส่งออกหน้าเอกสาร PDF เป็นไฟล์ภาพ JPG หรือ PNG ลงคลังภาพในเครื่อง หรือแชร์ส่งแชทได้ทันที");
            s.setTextColor(TEXT_SECONDARY);
            s.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
            s.setGravity(Gravity.CENTER);
            s.setPadding(0, dp(6), 0, dp(18));
            empty.addView(s);

            LinearLayout pickBtn = LiquidGlass.vectorActionPill(
                    this, R.drawable.ic_lg_file, "เลือกไฟล์ PDF", ACCENT_BLUE, Color.WHITE, v -> pickPdf());
            pickBtn.setLayoutParams(new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(46)));
            empty.addView(pickBtn);

            contentContainer.addView(empty);
            bottomDock.setVisibility(View.GONE);
            return;
        }

        // Selected PDF info card
        LinearLayout infoCard = makeCardBox();
        infoCard.setOrientation(LinearLayout.HORIZONTAL);
        infoCard.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams icLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        icLp.bottomMargin = dp(10);
        infoCard.setLayoutParams(icLp);

        LinearLayout infoCol = new LinearLayout(this);
        infoCol.setOrientation(LinearLayout.VERTICAL);
        infoCol.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        TextView nameTv = new TextView(this);
        nameTv.setText(sourcePdfName);
        nameTv.setTextColor(TEXT_PRIMARY);
        nameTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13.5f);
        nameTv.setTypeface(Typeface.DEFAULT_BOLD);
        nameTv.setSingleLine(true);
        nameTv.setEllipsize(TextUtils.TruncateAt.MIDDLE);
        infoCol.addView(nameTv);

        TextView metaTv = new TextView(this);
        metaTv.setText(String.format(Locale.US, "%d หน้า · %.2f MB",
                sourcePageCount, sourcePdfFile.length() / (1024.0 * 1024.0)));
        metaTv.setTextColor(TEXT_SECONDARY);
        metaTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
        infoCol.addView(metaTv);
        infoCard.addView(infoCol);

        TextView chgBtn = makePillText("เปลี่ยนไฟล์", 0xFFEFF6FF, ACCENT_BLUE);
        chgBtn.setOnClickListener(v -> {
            if (!isProcessing) pickPdf();
        });
        infoCard.addView(chgBtn);
        contentContainer.addView(infoCard);

        // Export options card
        LinearLayout optCard = makeCardBox();

        TextView lblRange = new TextView(this);
        lblRange.setText("หน้าที่ต้องการแปลง");
        lblRange.setTextColor(TEXT_PRIMARY);
        lblRange.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13f);
        lblRange.setTypeface(Typeface.DEFAULT_BOLD);
        lblRange.setPadding(0, 0, 0, dp(8));
        optCard.addView(lblRange);

        LinearLayout rangeToggleRow = new LinearLayout(this);
        rangeToggleRow.setOrientation(LinearLayout.HORIZONTAL);
        TextView allBtn = makePillText("ทุกหน้า (" + sourcePageCount + ")",
                allPages ? 0xFFEFF6FF : BG_SOFT, allPages ? ACCENT_BLUE : TEXT_SECONDARY);
        allBtn.setGravity(Gravity.CENTER);
        allBtn.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        allBtn.setOnClickListener(v -> {
            if (!isProcessing) {
                allPages = true;
                generatedImages.clear();
                renderUi();
            }
        });
        rangeToggleRow.addView(allBtn);

        View rg = new View(this);
        rg.setLayoutParams(new LinearLayout.LayoutParams(dp(8), 1));
        rangeToggleRow.addView(rg);

        TextView pickRangeBtn = makePillText("เลือกช่วงหน้า",
                !allPages ? 0xFFEFF6FF : BG_SOFT, !allPages ? ACCENT_BLUE : TEXT_SECONDARY);
        pickRangeBtn.setGravity(Gravity.CENTER);
        pickRangeBtn.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        pickRangeBtn.setOnClickListener(v -> {
            if (!isProcessing) {
                allPages = false;
                if (customRange.isEmpty()) customRange = sourcePageCount <= 1 ? "1" : "1-" + sourcePageCount;
                generatedImages.clear();
                renderUi();
            }
        });
        rangeToggleRow.addView(pickRangeBtn);
        optCard.addView(rangeToggleRow);

        if (!allPages) {
            EditText et = new EditText(this);
            et.setSingleLine(true);
            et.setText(customRange);
            et.setHint("เช่น 1-3 หรือ 1,4,6");
            et.setTextColor(TEXT_PRIMARY);
            et.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13.5f);
            et.setBackground(LiquidGlass.surface(this, 10, true, 0, false));
            et.setPadding(dp(12), dp(10), dp(12), dp(10));
            LinearLayout.LayoutParams etLp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            etLp.topMargin = dp(8);
            et.setLayoutParams(etLp);
            rangeEtRef = et;
            optCard.addView(et);
        }

        TextView lblFmt = new TextView(this);
        lblFmt.setText("รูปแบบไฟล์ & ความละเอียด");
        lblFmt.setTextColor(TEXT_PRIMARY);
        lblFmt.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13f);
        lblFmt.setTypeface(Typeface.DEFAULT_BOLD);
        lblFmt.setPadding(0, dp(14), 0, dp(8));
        optCard.addView(lblFmt);

        LinearLayout fmtRow = new LinearLayout(this);
        fmtRow.setOrientation(LinearLayout.HORIZONTAL);

        TextView fmtBtn = makePillText(formatPng ? "รูปแบบ: PNG" : "รูปแบบ: JPG", BG_SOFT, TEXT_PRIMARY);
        fmtBtn.setGravity(Gravity.CENTER);
        fmtBtn.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        fmtBtn.setOnClickListener(v -> {
            if (!isProcessing) {
                formatPng = !formatPng;
                generatedImages.clear();
                renderUi();
            }
        });
        fmtRow.addView(fmtBtn);

        View fg = new View(this);
        fg.setLayoutParams(new LinearLayout.LayoutParams(dp(8), 1));
        fmtRow.addView(fg);

        TextView resBtn = makePillText(highRes ? "ความชัด: 2400 px" : "ความชัด: 1600 px", BG_SOFT, TEXT_PRIMARY);
        resBtn.setGravity(Gravity.CENTER);
        resBtn.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        resBtn.setOnClickListener(v -> {
            if (!isProcessing) {
                highRes = !highRes;
                generatedImages.clear();
                renderUi();
            }
        });
        fmtRow.addView(resBtn);
        optCard.addView(fmtRow);

        contentContainer.addView(optCard);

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
            progTv.setText(String.format(Locale.US, "กำลังแปลงหน้า %d / %d...", progDone, progTotal));
            progTv.setTextColor(TEXT_SECONDARY);
            progTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
            progTv.setGravity(Gravity.CENTER);
            bottomDock.addView(progTv);
        } else {
            if (!generatedImages.isEmpty()) {
                LinearLayout doneCard = buildDoneCard();
                LinearLayout.LayoutParams dcLp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                dcLp.bottomMargin = dp(8);
                doneCard.setLayoutParams(dcLp);
                bottomDock.addView(doneCard);
            }
            LinearLayout runBtn = LiquidGlass.vectorActionPill(
                    this, R.drawable.ic_lg_pdf_img, "แปลงเป็นรูปภาพ",
                    ACCENT_EMERALD, Color.WHITE, v -> startConvertToImages());
            runBtn.setLayoutParams(new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(46)));
            bottomDock.addView(runBtn);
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
        }
    }

    private void importPdf(Uri uri) {
        generatedImages.clear();
        executor.execute(() -> {
            try {
                String name = queryDisplayName(uri, "document.pdf");
                File cache = new File(getCacheDir(), "pdf2img_src.pdf");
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
                    customRange = pages <= 1 ? "1" : "1-" + pages;
                    renderUi();
                });
            } catch (Exception e) {
                mainHandler.post(() -> Toast.makeText(this, "เปิด PDF ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    private void startConvertToImages() {
        if (isProcessing || sourcePdfFile == null) return;
        if (rangeEtRef != null) customRange = rangeEtRef.getText().toString();
        final List<Integer> targetPages = allPages
                ? parseRange("1-" + sourcePageCount, sourcePageCount)
                : parseRange(customRange, sourcePageCount);
        if (targetPages.isEmpty()) {
            Toast.makeText(this, "กรุณาระบุช่วงหน้าให้ถูกต้อง", Toast.LENGTH_SHORT).show();
            return;
        }

        final File src = sourcePdfFile;
        final int maxSide = highRes ? 2400 : 1600;
        final boolean png = formatPng;

        isProcessing = true;
        progDone = 0;
        progTotal = targetPages.size();
        generatedImages.clear();
        renderUi();

        String ts = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
        executor.execute(() -> {
            List<File> outFiles = new ArrayList<>();
            try (ParcelFileDescriptor pfd = ParcelFileDescriptor.open(src, ParcelFileDescriptor.MODE_READ_ONLY);
                 PdfRenderer r = new PdfRenderer(pfd)) {
                File dir = OcrShareProvider.getSharedDir(this);
                for (int i = 0; i < targetPages.size(); i++) {
                    int p0 = targetPages.get(i) - 1;
                    try (PdfRenderer.Page page = r.openPage(p0)) {
                        float pw = Math.max(72f, page.getWidth());
                        float ph = Math.max(72f, page.getHeight());
                        float s = (float) maxSide / Math.max(pw, ph);
                        int rw = Math.max(64, Math.round(pw * s));
                        int rh = Math.max(64, Math.round(ph * s));
                        Bitmap bmp = Bitmap.createBitmap(rw, rh, Bitmap.Config.ARGB_8888);
                        bmp.eraseColor(Color.WHITE);
                        page.render(bmp, null, null, PdfRenderer.Page.RENDER_MODE_FOR_PRINT);
                        String ext = png ? ".png" : ".jpg";
                        File out = new File(dir, String.format(Locale.US, "QDoc_P%03d_%s%s", targetPages.get(i), ts, ext));
                        try (FileOutputStream fos = new FileOutputStream(out)) {
                            bmp.compress(png ? Bitmap.CompressFormat.PNG : Bitmap.CompressFormat.JPEG, 92, fos);
                            fos.flush();
                        }
                        bmp.recycle();
                        outFiles.add(out);
                    }
                    final int doneNow = i + 1;
                    mainHandler.post(() -> {
                        progDone = doneNow;
                        renderUi();
                    });
                }
                File first = outFiles.get(0);
                RecentDocsStore.record(this, sourcePdfName, "PDF → รูปภาพ", first,
                        png ? "image/png" : "image/jpeg",
                        String.format(Locale.US, "ส่งออก %d รูป (%s)", outFiles.size(), png ? "PNG" : "JPG"), "");
                mainHandler.post(() -> {
                    isProcessing = false;
                    generatedImages.addAll(outFiles);
                    renderUi();
                });
            } catch (Exception e) {
                mainHandler.post(() -> {
                    isProcessing = false;
                    Toast.makeText(this, "แปลงรูปภาพไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show();
                    renderUi();
                });
            }
        });
    }

    private void saveAllToGallery() {
        if (generatedImages.isEmpty()) return;
        final List<File> snapshot = new ArrayList<>(generatedImages);
        final boolean png = formatPng;
        executor.execute(() -> {
            int saved = 0;
            for (File f : snapshot) {
                if (!f.exists()) continue;
                try {
                    ContentValues cv = new ContentValues();
                    cv.put(MediaStore.Images.Media.DISPLAY_NAME, f.getName());
                    cv.put(MediaStore.Images.Media.MIME_TYPE, png ? "image/png" : "image/jpeg");
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                        cv.put(MediaStore.Images.Media.RELATIVE_PATH,
                                Environment.DIRECTORY_PICTURES + "/QDoc");
                    }
                    Uri itemUri = getContentResolver().insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv);
                    if (itemUri != null) {
                        try (FileInputStream in = new FileInputStream(f);
                             OutputStream out = getContentResolver().openOutputStream(itemUri)) {
                            if (out != null) {
                                byte[] buf = new byte[65536];
                                int n;
                                while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                                out.flush();
                                saved++;
                            }
                        }
                    }
                } catch (Exception ignored) {}
            }
            final int count = saved;
            mainHandler.post(() -> Toast.makeText(this,
                    count > 0 ? ("บันทึก " + count + " รูปลงคลังภาพแล้ว") : "บันทึกไม่สำเร็จ",
                    Toast.LENGTH_SHORT).show());
        });
    }

    private void shareAllImages() {
        if (!ProEntitlementManager.requireProForShare(this)) return;
        if (generatedImages.isEmpty()) return;
        try {
            String mime = formatPng ? "image/png" : "image/jpeg";
            if (generatedImages.size() == 1) {
                File f = generatedImages.get(0);
                Uri u = OcrShareProvider.getUriForFile(f);
                Intent i = new Intent(Intent.ACTION_SEND);
                i.setType(mime);
                i.putExtra(Intent.EXTRA_STREAM, u);
                i.setClipData(ClipData.newRawUri(f.getName(), u));
                i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                startActivity(Intent.createChooser(i, "แชร์รูปภาพผ่าน..."));
            } else {
                ArrayList<Uri> uris = new ArrayList<>();
                ClipData cd = null;
                for (File f : generatedImages) {
                    Uri u = OcrShareProvider.getUriForFile(f);
                    uris.add(u);
                    if (cd == null) cd = ClipData.newRawUri(f.getName(), u);
                    else cd.addItem(new ClipData.Item(u));
                }
                Intent i = new Intent(Intent.ACTION_SEND_MULTIPLE);
                i.setType(mime);
                i.putParcelableArrayListExtra(Intent.EXTRA_STREAM, uris);
                if (cd != null) i.setClipData(cd);
                i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                startActivity(Intent.createChooser(i, "แชร์รูปภาพ (" + uris.size() + " รูป)"));
            }
        } catch (Exception e) {
            Toast.makeText(this, "แชร์รูปภาพไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show();
        }
    }

    private void sendFirstImageToOcr() {
        if (generatedImages.isEmpty()) return;
        File first = generatedImages.get(0);
        if (!first.exists()) return;
        Intent res = new Intent();
        res.putExtra(EXTRA_OCR_IMAGE_PATH, first.getAbsolutePath());
        setResult(RESULT_OK, res);
        finish();
    }

    private static List<Integer> parseRange(String expr, int maxPage) {
        Set<Integer> picked = new HashSet<>();
        String clean = (expr != null) ? expr.trim() : "";
        if (clean.isEmpty()) {
            for (int p = 1; p <= maxPage; p++) picked.add(p);
        } else {
            for (String part : clean.split("[,\\s]+")) {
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
