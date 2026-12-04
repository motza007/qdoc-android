package com.qtensor.ocr;

import android.Manifest;
import android.app.Activity;
import android.content.ClipData;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.database.Cursor;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.OpenableColumns;
import android.text.TextUtils;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.io.FileInputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Minimal multi-image to PDF composer:
 * pick multiple photos / camera captures, reorder up/down, rotate, convert to compact PDF,
 * then Save, Share, or send straight to OCR.
 */
public class ImageToPdfActivity extends Activity {

    public static final String EXTRA_OCR_PDF_PATH = "extra_ocr_pdf_path";

    private static final int REQ_PICK_IMAGES = 201;
    private static final int REQ_CAPTURE_PHOTO = 202;
    private static final int REQ_CAMERA_PERM = 203;
    private static final int REQ_SAVE_PDF = 204;

    private static final int TEXT_PRIMARY = 0xFF0F172A;
    private static final int TEXT_SECONDARY = 0xFF64748B;
    private static final int ACCENT_BLUE = 0xFF2563EB;
    private static final int ACCENT_EMERALD = 0xFF059669;
    private static final int ACCENT_RED = 0xFFDC2626;
    private static final int BG_SOFT = 0xFFF1F5F9;

    private static final class PageEntry {
        final PdfImageBuilder.ImageItem item;
        Bitmap thumb;

        PageEntry(PdfImageBuilder.ImageItem item) {
            this.item = item;
        }
    }

    private final List<PageEntry> pages = new ArrayList<>();
    private PdfImageBuilder.PageMode pageMode = PdfImageBuilder.PageMode.A4_FIT;
    private boolean isBuilding = false;
    private int buildDone = 0;
    private int buildTotal = 0;
    private File builtPdfFile = null;
    private int builtPageCount = 0;

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private final Handler mainHandler = new Handler(Looper.getMainLooper());

    private LinearLayout contentContainer;
    private LinearLayout bottomDock;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackground(LiquidGlass.canvasBackdrop(true));
        root.setFitsSystemWindows(true);

        // Minimal Top Header
        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.HORIZONTAL);
        topBar.setGravity(Gravity.CENTER_VERTICAL);
        topBar.setPadding(dp(14), dp(12), dp(14), dp(10));

        TextView backBtn = makePillText("← กลับ", BG_SOFT, TEXT_PRIMARY);
        backBtn.setOnClickListener(v -> finish());
        topBar.addView(backBtn);

        TextView titleTv = new TextView(this);
        titleTv.setText("รูปภาพ → PDF");
        titleTv.setTextColor(TEXT_PRIMARY);
        titleTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 17f);
        titleTv.setTypeface(Typeface.DEFAULT_BOLD);
        titleTv.setGravity(Gravity.CENTER);
        titleTv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        topBar.addView(titleTv);

        LinearLayout addTopBtn = LiquidGlass.vectorActionPill(
                this, R.drawable.ic_plus, "เพิ่มรูป", 0xFFEFF6FF, ACCENT_BLUE,
                v -> {
                    if (!isBuilding) launchMultiImagePicker();
                });
        addTopBtn.setPadding(dp(11), dp(6), dp(12), dp(6));
        topBar.addView(addTopBtn);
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
        clearEntries(false);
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

    private LinearLayout buildDoneCard() {
        LinearLayout doneCard = new LinearLayout(this);
        doneCard.setOrientation(LinearLayout.VERTICAL);
        doneCard.setBackground(LiquidGlass.surface(this, 16, true, ACCENT_EMERALD, false));
        doneCard.setPadding(dp(14), dp(14), dp(14), dp(14));
        LinearLayout.LayoutParams dcLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        dcLp.bottomMargin = dp(8);
        doneCard.setLayoutParams(dcLp);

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
        okTitle.setText("สร้างไฟล์ PDF สำเร็จ");
        okTitle.setTextColor(ACCENT_EMERALD);
        okTitle.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14.5f);
        okTitle.setTypeface(Typeface.DEFAULT_BOLD);
        titleCol.addView(okTitle);

        double mb = builtPdfFile.length() / (1024.0 * 1024.0);
        TextView okInfo = new TextView(this);
        okInfo.setText(String.format(Locale.US, "%s · %d หน้า · %.2f MB",
                builtPdfFile.getName(), builtPageCount, mb));
        okInfo.setTextColor(TEXT_SECONDARY);
        okInfo.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
        okInfo.setPadding(0, dp(2), 0, 0);
        titleCol.addView(okInfo);
        headerRow.addView(titleCol);

        headerRow.addView(makeVectorSquare(R.drawable.ic_close, BG_SOFT, TEXT_SECONDARY, true, v -> {
            builtPdfFile = null;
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
                v -> shareBuiltPdf(),
                null,
                0,
                null));
        return doneCard;
    }

    private void renderUi() {
        contentContainer.removeAllViews();
        bottomDock.removeAllViews();

        if (pages.isEmpty()) {
            LinearLayout empty = makeCardBox();
            empty.setGravity(Gravity.CENTER_HORIZONTAL);
            empty.setPadding(dp(18), dp(26), dp(18), dp(22));

            FrameLayout emptyWell = LiquidGlass.iconWell(this, R.drawable.ic_image, 48, 24, ACCENT_BLUE, true);
            LinearLayout.LayoutParams ewLp = new LinearLayout.LayoutParams(dp(48), dp(48));
            ewLp.bottomMargin = dp(12);
            emptyWell.setLayoutParams(ewLp);
            empty.addView(emptyWell);

            TextView title = new TextView(this);
            title.setText("รวมหลายรูปเป็นไฟล์ PDF");
            title.setTextColor(TEXT_PRIMARY);
            title.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 16f);
            title.setTypeface(Typeface.DEFAULT_BOLD);
            title.setGravity(Gravity.CENTER);
            empty.addView(title);

            TextView sub = new TextView(this);
            sub.setText("เลือกรูปหลายรูปพร้อมกัน จัดลำดับ หมุนภาพ แล้วบันทึก แชร์ หรือส่งไปสแกน OCR ได้ทันที");
            sub.setTextColor(TEXT_SECONDARY);
            sub.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
            sub.setGravity(Gravity.CENTER);
            sub.setPadding(0, dp(6), 0, dp(18));
            empty.addView(sub);

            LinearLayout pickBtn = LiquidGlass.vectorActionPill(
                    this, R.drawable.ic_plus, "เลือกรูปหลายรูปจากเครื่อง",
                    ACCENT_BLUE, Color.WHITE, v -> launchMultiImagePicker());
            LinearLayout.LayoutParams pbLp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(46));
            pbLp.bottomMargin = dp(10);
            pickBtn.setLayoutParams(pbLp);
            empty.addView(pickBtn);

            LinearLayout camBtn = LiquidGlass.vectorActionPill(
                    this, R.drawable.ic_lg_camera, "ถ่ายภาพเพิ่ม",
                    BG_SOFT, TEXT_PRIMARY, v -> launchCameraCapture());
            camBtn.setLayoutParams(new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(44)));
            empty.addView(camBtn);

            contentContainer.addView(empty);
            if (!isBuilding && builtPdfFile != null && builtPdfFile.exists()) {
                bottomDock.setVisibility(View.VISIBLE);
                bottomDock.addView(buildDoneCard());
            } else {
                bottomDock.setVisibility(View.GONE);
            }
            return;
        }

        bottomDock.setVisibility(View.VISIBLE);

        // Compact Controls Row: count + page size mode + clear
        LinearLayout metaRow = new LinearLayout(this);
        metaRow.setOrientation(LinearLayout.HORIZONTAL);
        metaRow.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams mrLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        mrLp.bottomMargin = dp(10);
        metaRow.setLayoutParams(mrLp);

        TextView countTv = new TextView(this);
        countTv.setText(String.format(Locale.US, "ทั้งหมด %d หน้า", pages.size()));
        countTv.setTextColor(TEXT_PRIMARY);
        countTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13f);
        countTv.setTypeface(Typeface.DEFAULT_BOLD);
        countTv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        metaRow.addView(countTv);

        TextView modeBtn = makePillText(
                pageMode == PdfImageBuilder.PageMode.A4_FIT ? "ขนาด: A4 พอดีหน้า" : "ขนาด: พอดีรูป",
                BG_SOFT, TEXT_PRIMARY);
        modeBtn.setOnClickListener(v -> {
            if (isBuilding) return;
            pageMode = (pageMode == PdfImageBuilder.PageMode.A4_FIT)
                    ? PdfImageBuilder.PageMode.ORIGINAL_SIZE
                    : PdfImageBuilder.PageMode.A4_FIT;
            builtPdfFile = null;
            renderUi();
        });
        metaRow.addView(modeBtn);

        View sp = new View(this);
        sp.setLayoutParams(new LinearLayout.LayoutParams(dp(6), 1));
        metaRow.addView(sp);

        TextView clearBtn = makePillText("ล้าง", 0xFFFEF2F2, ACCENT_RED);
        clearBtn.setOnClickListener(v -> {
            if (!isBuilding) clearEntries(true);
        });
        metaRow.addView(clearBtn);

        contentContainer.addView(metaRow);

        // Reorderable Image Page Cards
        for (int i = 0; i < pages.size(); i++) {
            final int idx = i;
            final PageEntry entry = pages.get(i);

            LinearLayout card = new LinearLayout(this);
            card.setOrientation(LinearLayout.HORIZONTAL);
            card.setGravity(Gravity.CENTER_VERTICAL);
            card.setBackground(LiquidGlass.surface(this, 14, true, 0, false));
            card.setPadding(dp(10), dp(10), dp(10), dp(10));
            LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            clp.bottomMargin = dp(8);
            card.setLayoutParams(clp);

            ImageView iv = new ImageView(this);
            iv.setScaleType(ImageView.ScaleType.CENTER_CROP);
            iv.setBackground(LiquidGlass.solidPill(this, 8, BG_SOFT));
            iv.setClipToOutline(true);
            if (entry.thumb != null && !entry.thumb.isRecycled()) {
                iv.setImageBitmap(entry.thumb);
            }
            LinearLayout.LayoutParams ivLp = new LinearLayout.LayoutParams(dp(56), dp(72));
            ivLp.rightMargin = dp(10);
            iv.setLayoutParams(ivLp);
            card.addView(iv);

            LinearLayout infoCol = new LinearLayout(this);
            infoCol.setOrientation(LinearLayout.VERTICAL);
            infoCol.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

            TextView numTv = new TextView(this);
            numTv.setText(String.format(Locale.US, "หน้า %d", idx + 1));
            numTv.setTextColor(ACCENT_BLUE);
            numTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
            numTv.setTypeface(Typeface.DEFAULT_BOLD);
            infoCol.addView(numTv);

            TextView nameTv = new TextView(this);
            nameTv.setText(entry.item.name);
            nameTv.setTextColor(TEXT_SECONDARY);
            nameTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11.5f);
            nameTv.setSingleLine(true);
            nameTv.setEllipsize(TextUtils.TruncateAt.MIDDLE);
            infoCol.addView(nameTv);

            card.addView(infoCol);

            // Crisp vector reorder/rotate/remove controls
            card.addView(makeVectorSquare(R.drawable.ic_arrow_up, BG_SOFT, TEXT_PRIMARY,
                    idx > 0 && !isBuilding, v -> movePage(idx, idx - 1)));
            card.addView(makeVectorSquare(R.drawable.ic_arrow_down, BG_SOFT, TEXT_PRIMARY,
                    idx + 1 < pages.size() && !isBuilding, v -> movePage(idx, idx + 1)));
            card.addView(makeVectorSquare(R.drawable.ic_rotate_cw, BG_SOFT, TEXT_PRIMARY,
                    !isBuilding, v -> rotatePage(idx)));
            card.addView(makeVectorSquare(R.drawable.ic_close, 0xFFFEF2F2, ACCENT_RED,
                    !isBuilding, v -> removePage(idx)));

            contentContainer.addView(card);
        }

        // Bottom Dock: Progress or Convert CTA
        if (isBuilding) {
            ProgressBar pb = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
            pb.setMax(Math.max(1, buildTotal));
            pb.setProgress(buildDone);
            LinearLayout.LayoutParams pbLp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(8));
            pbLp.bottomMargin = dp(6);
            pb.setLayoutParams(pbLp);
            bottomDock.addView(pb);

            TextView progTv = new TextView(this);
            progTv.setText(String.format(Locale.US, "กำลังสร้าง PDF หน้า %d / %d...", buildDone, buildTotal));
            progTv.setTextColor(TEXT_SECONDARY);
            progTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
            progTv.setGravity(Gravity.CENTER);
            bottomDock.addView(progTv);
        } else {
            if (builtPdfFile != null && builtPdfFile.exists()) {
                bottomDock.addView(buildDoneCard());
            }

            LinearLayout dockRow = new LinearLayout(this);
            dockRow.setOrientation(LinearLayout.HORIZONTAL);

            LinearLayout camMoreBtn = LiquidGlass.vectorActionPill(
                    this, R.drawable.ic_lg_camera, "ถ่ายเพิ่ม",
                    BG_SOFT, TEXT_PRIMARY, v -> launchCameraCapture());
            camMoreBtn.setLayoutParams(new LinearLayout.LayoutParams(0, dp(46), 0.9f));
            dockRow.addView(camMoreBtn);

            View gap = new View(this);
            gap.setLayoutParams(new LinearLayout.LayoutParams(dp(8), 1));
            dockRow.addView(gap);

            LinearLayout convertBtn = LiquidGlass.vectorActionPill(
                    this, R.drawable.ic_lg_file,
                    String.format(Locale.US, "แปลงเป็น PDF (%d หน้า)", pages.size()),
                    ACCENT_EMERALD, Color.WHITE, v -> startBuildPdf());
            convertBtn.setLayoutParams(new LinearLayout.LayoutParams(0, dp(46), 1.6f));
            dockRow.addView(convertBtn);

            bottomDock.addView(dockRow);
        }
    }

    private FrameLayout makeVectorSquare(int iconRes, int bgCol, int iconTint,
                                         boolean enabled, View.OnClickListener onClick) {
        FrameLayout btn = LiquidGlass.vectorIconSquare(this, iconRes, 32, 16, bgCol, iconTint, enabled, onClick);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(dp(32), dp(32));
        lp.leftMargin = dp(4);
        btn.setLayoutParams(lp);
        return btn;
    }

    private void launchMultiImagePicker() {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("image/*");
        i.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
        startActivityForResult(i, REQ_PICK_IMAGES);
    }

    private void launchCameraCapture() {
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.CAMERA}, REQ_CAMERA_PERM);
            return;
        }
        String ts = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
        File outFile = new File(getCacheDir(), "pdf_cam_" + ts + ".jpg");
        Intent i = new Intent(this, DocumentCameraActivity.class);
        i.putExtra(DocumentCameraActivity.EXTRA_OUTPUT_PATH, outFile.getAbsolutePath());
        startActivityForResult(i, REQ_CAPTURE_PHOTO);
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == REQ_CAMERA_PERM && grantResults.length > 0
                && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            launchCameraCapture();
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK) return;

        if (requestCode == REQ_PICK_IMAGES && data != null) {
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
            if (!uris.isEmpty()) {
                addImageUris(uris);
            }
        } else if (requestCode == REQ_CAPTURE_PHOTO) {
            String outPath = (data != null) ? data.getStringExtra(DocumentCameraActivity.EXTRA_OUTPUT_PATH) : null;
            if (outPath != null && !outPath.isEmpty()) {
                File f = new File(outPath);
                if (f.exists() && f.length() > 0) {
                    List<Uri> one = new ArrayList<>();
                    one.add(Uri.fromFile(f));
                    addImageUris(one);
                }
            }
        } else if (requestCode == REQ_SAVE_PDF && data != null && data.getData() != null) {
            saveBuiltPdfToUri(data.getData());
        }
    }

    private void addImageUris(List<Uri> uris) {
        builtPdfFile = null;
        final List<PageEntry> added = new ArrayList<>();
        for (Uri u : uris) {
            String name = queryDisplayName(u, "image.jpg");
            PageEntry entry = new PageEntry(new PdfImageBuilder.ImageItem(u, name, 0));
            pages.add(entry);
            added.add(entry);
        }
        renderUi();
        executor.execute(() -> {
            for (PageEntry entry : added) {
                loadThumbnailSync(entry);
                mainHandler.post(this::renderUi);
            }
        });
    }

    private void loadThumbnailSync(PageEntry entry) {
        try {
            Bitmap b = PdfImageBuilder.decodeOrientedBitmap(this, entry.item.uri, 180, entry.item.rotationDeg);
            Bitmap old = entry.thumb;
            entry.thumb = b;
            if (old != null && !old.isRecycled()) {
                old.recycle();
            }
        } catch (Exception ignored) {}
    }

    private void movePage(int from, int to) {
        if (from < 0 || from >= pages.size() || to < 0 || to >= pages.size() || from == to) return;
        PageEntry item = pages.remove(from);
        pages.add(to, item);
        builtPdfFile = null;
        renderUi();
    }

    private void rotatePage(int idx) {
        if (idx < 0 || idx >= pages.size()) return;
        final PageEntry entry = pages.get(idx);
        entry.item.rotationDeg = (entry.item.rotationDeg + 90) % 360;
        builtPdfFile = null;
        executor.execute(() -> {
            loadThumbnailSync(entry);
            mainHandler.post(this::renderUi);
        });
    }

    private void removePage(int idx) {
        if (idx < 0 || idx >= pages.size()) return;
        PageEntry removed = pages.remove(idx);
        if (removed.thumb != null && !removed.thumb.isRecycled()) {
            removed.thumb.recycle();
        }
        builtPdfFile = null;
        renderUi();
    }

    private void clearEntries(boolean refresh) {
        for (PageEntry entry : pages) {
            if (entry.thumb != null && !entry.thumb.isRecycled()) {
                entry.thumb.recycle();
            }
        }
        pages.clear();
        builtPdfFile = null;
        if (refresh) renderUi();
    }

    private void startBuildPdf() {
        if (isBuilding || pages.isEmpty()) return;
        isBuilding = true;
        buildDone = 0;
        buildTotal = pages.size();
        builtPdfFile = null;

        final List<PdfImageBuilder.ImageItem> snapshot = new ArrayList<>(pages.size());
        for (PageEntry e : pages) {
            snapshot.add(new PdfImageBuilder.ImageItem(e.item.uri, e.item.name, e.item.rotationDeg));
        }
        final PdfImageBuilder.PageMode selectedMode = pageMode;
        String ts = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
        final File outFile = new File(OcrShareProvider.getSharedDir(this), "QDoc_" + ts + ".pdf");

        renderUi();
        executor.execute(() -> {
            try {
                PdfImageBuilder.buildPdf(this, snapshot, selectedMode, outFile, (done, total) ->
                        mainHandler.post(() -> {
                            buildDone = done;
                            buildTotal = total;
                            renderUi();
                        }));
                RecentDocsStore.record(this, outFile.getName(), "รูป → PDF", outFile,
                        "application/pdf", String.format(Locale.US, "%d หน้า", snapshot.size()), "");
                mainHandler.post(() -> {
                    isBuilding = false;
                    builtPdfFile = outFile;
                    builtPageCount = snapshot.size();
                    renderUi();
                });
            } catch (Exception e) {
                mainHandler.post(() -> {
                    isBuilding = false;
                    Toast.makeText(this, "สร้าง PDF ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show();
                    renderUi();
                });
            }
        });
    }

    private void launchSavePdf() {
        if (builtPdfFile == null || !builtPdfFile.exists()) return;
        Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("application/pdf");
        i.putExtra(Intent.EXTRA_TITLE, builtPdfFile.getName());
        startActivityForResult(i, REQ_SAVE_PDF);
    }

    private void saveBuiltPdfToUri(Uri dstUri) {
        if (builtPdfFile == null || !builtPdfFile.exists()) return;
        final File src = builtPdfFile;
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

    private void shareBuiltPdf() {
        if (!ProEntitlementManager.requireProForShare(this)) return;
        if (builtPdfFile == null || !builtPdfFile.exists()) return;
        try {
            Uri uri = OcrShareProvider.getUriForFile(builtPdfFile);
            Intent intent = new Intent(Intent.ACTION_SEND);
            intent.setType("application/pdf");
            intent.putExtra(Intent.EXTRA_STREAM, uri);
            intent.putExtra(Intent.EXTRA_SUBJECT, builtPdfFile.getName());
            intent.setClipData(ClipData.newRawUri(builtPdfFile.getName(), uri));
            intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            startActivity(Intent.createChooser(intent, "แชร์ไฟล์ PDF ผ่าน..."));
        } catch (Exception e) {
            Toast.makeText(this, "แชร์ PDF ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show();
        }
    }

    private void sendPdfToOcr() {
        if (builtPdfFile == null || !builtPdfFile.exists()) return;
        Intent res = new Intent();
        res.putExtra(EXTRA_OCR_PDF_PATH, builtPdfFile.getAbsolutePath());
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
