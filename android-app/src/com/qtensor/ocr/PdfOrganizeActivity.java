package com.qtensor.ocr;

import android.app.Activity;
import android.content.ClipData;
import android.content.Intent;
import android.database.Cursor;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.graphics.Matrix;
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
import android.widget.FrameLayout;
import android.widget.ImageView;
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
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Single-purpose PDF Page Organizer: reorder up/down, rotate 90°, delete unwanted pages,
 * and build a clean reassembled PDF with bottom-anchored result actions.
 */
public class PdfOrganizeActivity extends Activity {

    private static final int REQ_PICK_PDF = 801;
    private static final int REQ_SAVE_PDF = 802;

    private static final int TEXT_PRIMARY = 0xFF0F172A;
    private static final int TEXT_SECONDARY = 0xFF64748B;
    private static final int ACCENT_BLUE = 0xFF2563EB;
    private static final int ACCENT_EMERALD = 0xFF059669;
    private static final int ACCENT_RED = 0xFFDC2626;
    private static final int BG_SOFT = 0xFFF1F5F9;

    private static final class PageNode {
        final int origZeroIndex;
        int rotationDeg = 0;
        Bitmap baseThumb = null;
        Bitmap rotatedThumb = null;

        PageNode(int origZeroIndex) {
            this.origZeroIndex = origZeroIndex;
        }
    }

    private File sourcePdfFile = null;
    private String sourcePdfName = "";
    private final List<PageNode> pages = new ArrayList<>();

    private boolean isProcessing = false;
    private int progDone = 0;
    private int progTotal = 0;
    private File outputPdfFile = null;
    private int outputPageCount = 0;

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

        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.HORIZONTAL);
        topBar.setGravity(Gravity.CENTER_VERTICAL);
        topBar.setPadding(dp(14), dp(12), dp(14), dp(8));

        TextView backBtn = makePillText("← กลับ", BG_SOFT, TEXT_PRIMARY);
        backBtn.setOnClickListener(v -> finish());
        topBar.addView(backBtn);

        TextView titleTv = new TextView(this);
        titleTv.setText("จัดหน้า PDF");
        titleTv.setTextColor(TEXT_PRIMARY);
        titleTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 17f);
        titleTv.setTypeface(Typeface.DEFAULT_BOLD);
        titleTv.setGravity(Gravity.CENTER);
        titleTv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        topBar.addView(titleTv);

        LinearLayout pickTop = LiquidGlass.vectorActionPill(
                this, R.drawable.ic_lg_file, "เลือก PDF", 0xFFEFF6FF, ACCENT_BLUE,
                v -> {
                    if (!isProcessing) pickPdf();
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
    }

    @Override
    protected void onDestroy() {
        recycleAllThumbs();
        executor.shutdownNow();
        super.onDestroy();
    }

    private int dp(int v) {
        return LiquidGlass.dp(this, v);
    }

    private void recycleAllThumbs() {
        for (PageNode n : pages) {
            if (n.rotatedThumb != null && n.rotatedThumb != n.baseThumb && !n.rotatedThumb.isRecycled()) {
                n.rotatedThumb.recycle();
            }
            if (n.baseThumb != null && !n.baseThumb.isRecycled()) {
                n.baseThumb.recycle();
            }
        }
        pages.clear();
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
        okTitle.setText("จัดเรียงหน้า PDF สำเร็จ");
        okTitle.setTextColor(ACCENT_EMERALD);
        okTitle.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14.5f);
        okTitle.setTypeface(Typeface.DEFAULT_BOLD);
        titleCol.addView(okTitle);

        double mb = outputPdfFile.length() / (1024.0 * 1024.0);
        TextView okInfo = new TextView(this);
        okInfo.setText(String.format(Locale.US, "%s · %d หน้า · %.2f MB",
                outputPdfFile.getName(), outputPageCount, mb));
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
        contentContainer.removeAllViews();
        bottomDock.removeAllViews();

        if (sourcePdfFile == null || pages.isEmpty()) {
            LinearLayout empty = makeCardBox();
            empty.setGravity(Gravity.CENTER_HORIZONTAL);
            empty.setPadding(dp(18), dp(26), dp(18), dp(22));

            FrameLayout well = LiquidGlass.iconWell(this, R.drawable.ic_lg_organize, 48, 24, ACCENT_BLUE, true);
            LinearLayout.LayoutParams wLp = new LinearLayout.LayoutParams(dp(48), dp(48));
            wLp.bottomMargin = dp(12);
            well.setLayoutParams(wLp);
            empty.addView(well);

            TextView t = new TextView(this);
            t.setText("หมุน ลบ และสลับหน้าในไฟล์ PDF");
            t.setTextColor(TEXT_PRIMARY);
            t.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 16f);
            t.setTypeface(Typeface.DEFAULT_BOLD);
            empty.addView(t);

            TextView s = new TextView(this);
            s.setText("เลือกไฟล์ PDF เพื่อหมุนหน้าที่เอียง ลบหน้าเปล่า หรือสลับลำดับหน้าตามต้องการ");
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
            if (!isProcessing && outputPdfFile != null && outputPdfFile.exists()) {
                bottomDock.setVisibility(View.VISIBLE);
                bottomDock.addView(buildDoneCard());
            } else {
                bottomDock.setVisibility(View.GONE);
            }
            return;
        }

        LinearLayout metaRow = new LinearLayout(this);
        metaRow.setOrientation(LinearLayout.HORIZONTAL);
        metaRow.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams mrLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        mrLp.bottomMargin = dp(10);
        metaRow.setLayoutParams(mrLp);

        TextView countTv = new TextView(this);
        countTv.setText(String.format(Locale.US, "%s · เหลือ %d หน้า", sourcePdfName, pages.size()));
        countTv.setTextColor(TEXT_PRIMARY);
        countTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13f);
        countTv.setTypeface(Typeface.DEFAULT_BOLD);
        countTv.setSingleLine(true);
        countTv.setEllipsize(TextUtils.TruncateAt.MIDDLE);
        countTv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        metaRow.addView(countTv);
        contentContainer.addView(metaRow);

        for (int i = 0; i < pages.size(); i++) {
            final int idx = i;
            PageNode node = pages.get(i);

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
            iv.setScaleType(ImageView.ScaleType.FIT_CENTER);
            iv.setBackground(LiquidGlass.solidPill(this, 8, BG_SOFT));
            iv.setClipToOutline(true);
            Bitmap shown = (node.rotatedThumb != null && !node.rotatedThumb.isRecycled())
                    ? node.rotatedThumb : node.baseThumb;
            if (shown != null && !shown.isRecycled()) {
                iv.setImageBitmap(shown);
            }
            LinearLayout.LayoutParams ivLp = new LinearLayout.LayoutParams(dp(56), dp(72));
            ivLp.rightMargin = dp(10);
            iv.setLayoutParams(ivLp);
            card.addView(iv);

            LinearLayout infoCol = new LinearLayout(this);
            infoCol.setOrientation(LinearLayout.VERTICAL);
            infoCol.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

            TextView numTv = new TextView(this);
            numTv.setText(String.format(Locale.US, "ลำดับ %d (หน้าเดิม %d)", idx + 1, node.origZeroIndex + 1));
            numTv.setTextColor(ACCENT_BLUE);
            numTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
            numTv.setTypeface(Typeface.DEFAULT_BOLD);
            infoCol.addView(numTv);

            TextView rotTv = new TextView(this);
            rotTv.setText(node.rotationDeg == 0 ? "แนวตั้งปกติ" : ("หมุน " + node.rotationDeg + "°"));
            rotTv.setTextColor(TEXT_SECONDARY);
            rotTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11.5f);
            infoCol.addView(rotTv);
            card.addView(infoCol);

            card.addView(makeVectorSquare(R.drawable.ic_arrow_up, BG_SOFT, TEXT_PRIMARY,
                    idx > 0 && !isProcessing, v -> moveNode(idx, idx - 1)));
            card.addView(makeVectorSquare(R.drawable.ic_arrow_down, BG_SOFT, TEXT_PRIMARY,
                    idx + 1 < pages.size() && !isProcessing, v -> moveNode(idx, idx + 1)));
            card.addView(makeVectorSquare(R.drawable.ic_rotate_cw, BG_SOFT, TEXT_PRIMARY,
                    !isProcessing, v -> rotateNode(idx)));
            card.addView(makeVectorSquare(R.drawable.ic_close, 0xFFFEF2F2, ACCENT_RED,
                    pages.size() > 1 && !isProcessing, v -> removeNode(idx)));

            contentContainer.addView(card);
        }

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
            progTv.setText(String.format(Locale.US, "กำลังสร้าง PDF หน้า %d / %d...", progDone, progTotal));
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

            LinearLayout buildBtn = LiquidGlass.vectorActionPill(
                    this, R.drawable.ic_lg_organize,
                    String.format(Locale.US, "บันทึก PDF ใหม่ (%d หน้า)", pages.size()),
                    ACCENT_EMERALD, Color.WHITE, v -> startBuildOrganizedPdf());
            buildBtn.setLayoutParams(new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(46)));
            bottomDock.addView(buildBtn);
        }
    }

    private void moveNode(int from, int to) {
        if (from < 0 || from >= pages.size() || to < 0 || to >= pages.size() || from == to) return;
        PageNode n = pages.remove(from);
        pages.add(to, n);
        outputPdfFile = null;
        renderUi();
    }

    private void rotateNode(int idx) {
        if (idx < 0 || idx >= pages.size()) return;
        PageNode n = pages.get(idx);
        n.rotationDeg = (n.rotationDeg + 90) % 360;
        if (n.rotatedThumb != null && n.rotatedThumb != n.baseThumb && !n.rotatedThumb.isRecycled()) {
            n.rotatedThumb.recycle();
        }
        if (n.baseThumb != null && !n.baseThumb.isRecycled()) {
            if (n.rotationDeg == 0) {
                n.rotatedThumb = n.baseThumb;
            } else {
                Matrix m = new Matrix();
                m.postRotate(n.rotationDeg);
                n.rotatedThumb = Bitmap.createBitmap(n.baseThumb, 0, 0,
                        n.baseThumb.getWidth(), n.baseThumb.getHeight(), m, true);
            }
        }
        outputPdfFile = null;
        renderUi();
    }

    private void removeNode(int idx) {
        if (pages.size() <= 1 || idx < 0 || idx >= pages.size()) return;
        PageNode removed = pages.remove(idx);
        if (removed.rotatedThumb != null && removed.rotatedThumb != removed.baseThumb && !removed.rotatedThumb.isRecycled()) {
            removed.rotatedThumb.recycle();
        }
        if (removed.baseThumb != null && !removed.baseThumb.isRecycled()) {
            removed.baseThumb.recycle();
        }
        outputPdfFile = null;
        renderUi();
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
                File cache = new File(getCacheDir(), "org_src.pdf");
                try (InputStream in = getContentResolver().openInputStream(uri);
                     FileOutputStream out = new FileOutputStream(cache)) {
                    if (in == null) throw new IllegalStateException("Cannot open PDF");
                    byte[] buf = new byte[65536];
                    int n;
                    while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                    out.flush();
                }
                int count;
                try (ParcelFileDescriptor pfd = ParcelFileDescriptor.open(cache, ParcelFileDescriptor.MODE_READ_ONLY);
                     PdfRenderer r = new PdfRenderer(pfd)) {
                    count = r.getPageCount();
                }
                if (count <= 0) throw new IllegalStateException("PDF ไม่มีหน้าเอกสาร");

                final List<PageNode> fresh = new ArrayList<>(count);
                for (int i = 0; i < count; i++) fresh.add(new PageNode(i));

                mainHandler.post(() -> {
                    recycleAllThumbs();
                    sourcePdfFile = cache;
                    sourcePdfName = name;
                    pages.addAll(fresh);
                    renderUi();
                });

                try (ParcelFileDescriptor pfd = ParcelFileDescriptor.open(cache, ParcelFileDescriptor.MODE_READ_ONLY);
                     PdfRenderer r = new PdfRenderer(pfd)) {
                    for (int i = 0; i < fresh.size(); i++) {
                        PageNode node = fresh.get(i);
                        try (PdfRenderer.Page page = r.openPage(i)) {
                            float pw = Math.max(72f, page.getWidth());
                            float ph = Math.max(72f, page.getHeight());
                            float s = 180f / Math.max(pw, ph);
                            Bitmap bmp = Bitmap.createBitmap(
                                    Math.max(32, Math.round(pw * s)),
                                    Math.max(32, Math.round(ph * s)),
                                    Bitmap.Config.ARGB_8888);
                            bmp.eraseColor(Color.WHITE);
                            page.render(bmp, null, null, PdfRenderer.Page.RENDER_MODE_FOR_DISPLAY);
                            node.baseThumb = bmp;
                            node.rotatedThumb = bmp;
                        }
                        if ((i + 1) % 3 == 0 || i + 1 == fresh.size()) {
                            mainHandler.post(this::renderUi);
                        }
                    }
                }
            } catch (Exception e) {
                mainHandler.post(() -> Toast.makeText(this, "เปิด PDF ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    private void startBuildOrganizedPdf() {
        if (isProcessing || sourcePdfFile == null || pages.isEmpty()) return;
        List<PdfImageBuilder.PdfPageSpec> specs = new ArrayList<>(pages.size());
        for (PageNode n : pages) {
            specs.add(new PdfImageBuilder.PdfPageSpec(sourcePdfFile, n.origZeroIndex, n.rotationDeg));
        }

        isProcessing = true;
        progDone = 0;
        progTotal = specs.size();
        outputPdfFile = null;
        renderUi();

        String ts = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
        File outFile = new File(OcrShareProvider.getSharedDir(this), "QDoc_Organized_" + ts + ".pdf");
        executor.execute(() -> {
            try {
                PdfImageBuilder.buildPdfFromPdfPages(specs, 1800, 86, outFile, (done, total) ->
                        mainHandler.post(() -> {
                            progDone = done;
                            progTotal = total;
                            renderUi();
                        }));
                RecentDocsStore.record(this, outFile.getName(), "จัดหน้า PDF", outFile,
                        "application/pdf", String.format(Locale.US, "%d หน้า · %s", specs.size(), sourcePdfName), "");
                mainHandler.post(() -> {
                    isProcessing = false;
                    outputPdfFile = outFile;
                    outputPageCount = specs.size();
                    renderUi();
                });
            } catch (Exception e) {
                mainHandler.post(() -> {
                    isProcessing = false;
                    Toast.makeText(this, "จัดหน้า PDF ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show();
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
