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
import android.text.Editable;
import android.text.InputType;
import android.text.TextUtils;
import android.text.TextWatcher;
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
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Single-purpose Password-Protect PDF activity using standard PDF 1.4 RC4-128 encryption.
 */
public class PdfProtectActivity extends Activity {

    private static final int REQ_PICK_PDF = 951;
    private static final int REQ_SAVE_PDF = 952;

    private static final int TEXT_PRIMARY = 0xFF0F172A;
    private static final int TEXT_SECONDARY = 0xFF64748B;
    private static final int ACCENT_BLUE = 0xFF2563EB;
    private static final int ACCENT_EMERALD = 0xFF059669;
    private static final int ACCENT_INDIGO = 0xFF4F46E5;
    private static final int BG_SOFT = 0xFFF1F5F9;

    private File sourcePdfFile = null;
    private String sourcePdfName = "";
    private int sourcePageCount = 0;

    private String passwordText = "";
    private String confirmText = "";
    private boolean showPassword = false;

    private boolean isProcessing = false;
    private int progDone = 0;
    private int progTotal = 0;
    private File outputPdfFile = null;

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private final Handler mainHandler = new Handler(Looper.getMainLooper());

    private LinearLayout contentContainer;
    private LinearLayout bottomDock;
    private EditText pwdEtRef = null;
    private EditText confirmEtRef = null;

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
        titleTv.setText("ตั้งรหัส PDF");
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
        okTitle.setText("ตั้งรหัสผ่าน PDF สำเร็จ");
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

        FrameLayout closeBtn = LiquidGlass.vectorIconSquare(
                this, R.drawable.ic_close, 32, 16, BG_SOFT, TEXT_SECONDARY, true, v -> {
                    outputPdfFile = null;
                    renderUi();
                });
        closeBtn.setLayoutParams(new LinearLayout.LayoutParams(dp(32), dp(32)));
        headerRow.addView(closeBtn);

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
        if (pwdEtRef != null) passwordText = pwdEtRef.getText().toString();
        if (confirmEtRef != null) confirmText = confirmEtRef.getText().toString();
        pwdEtRef = null;
        confirmEtRef = null;
        contentContainer.removeAllViews();
        bottomDock.removeAllViews();

        if (sourcePdfFile == null) {
            LinearLayout empty = makeCardBox();
            empty.setGravity(Gravity.CENTER_HORIZONTAL);
            empty.setPadding(dp(18), dp(26), dp(18), dp(22));

            FrameLayout well = LiquidGlass.iconWell(this, R.drawable.ic_shield_lock, 48, 24, ACCENT_INDIGO, true);
            LinearLayout.LayoutParams wLp = new LinearLayout.LayoutParams(dp(48), dp(48));
            wLp.bottomMargin = dp(12);
            well.setLayoutParams(wLp);
            empty.addView(well);

            TextView t = new TextView(this);
            t.setText("เข้ารหัสป้องกันไฟล์ PDF ด้วยรหัสผ่าน");
            t.setTextColor(TEXT_PRIMARY);
            t.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 16f);
            t.setTypeface(Typeface.DEFAULT_BOLD);
            t.setGravity(Gravity.CENTER);
            empty.addView(t);

            TextView s = new TextView(this);
            s.setText("เข้ารหัสเอกสารสำคัญด้วยมาตรฐาน PDF 128-bit ต้องใส่รหัสผ่านทุกครั้งที่เปิดไฟล์");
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

        // Selected file card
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

        // Password card
        LinearLayout pwdCard = makeCardBox();

        LinearLayout hdrRow = new LinearLayout(this);
        hdrRow.setOrientation(LinearLayout.HORIZONTAL);
        hdrRow.setGravity(Gravity.CENTER_VERTICAL);

        TextView lbl = new TextView(this);
        lbl.setText("กำหนดรหัสผ่านเปิดไฟล์");
        lbl.setTextColor(TEXT_PRIMARY);
        lbl.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14f);
        lbl.setTypeface(Typeface.DEFAULT_BOLD);
        lbl.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        hdrRow.addView(lbl);

        TextView showToggle = makePillText(showPassword ? "ซ่อนรหัส" : "แสดงรหัส", BG_SOFT, ACCENT_BLUE);
        showToggle.setPadding(dp(10), dp(5), dp(10), dp(5));
        showToggle.setOnClickListener(v -> {
            showPassword = !showPassword;
            renderUi();
        });
        hdrRow.addView(showToggle);
        pwdCard.addView(hdrRow);

        int inputType = showPassword
                ? (InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD)
                : (InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD);

        EditText et1 = new EditText(this);
        et1.setSingleLine(true);
        et1.setInputType(inputType);
        et1.setText(passwordText);
        et1.setHint("รหัสผ่าน (อย่างน้อย 4 ตัวอักษร)");
        et1.setTextColor(TEXT_PRIMARY);
        et1.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14f);
        et1.setBackground(LiquidGlass.surface(this, 10, true, 0, false));
        et1.setPadding(dp(12), dp(10), dp(12), dp(10));
        LinearLayout.LayoutParams lp1 = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp1.topMargin = dp(10);
        lp1.bottomMargin = dp(8);
        et1.setLayoutParams(lp1);
        et1.addTextChangedListener(new TextWatcher() {
            @Override public void beforeTextChanged(CharSequence s, int start, int count, int after) {}
            @Override public void onTextChanged(CharSequence s, int start, int before, int count) {}
            @Override public void afterTextChanged(Editable s) { passwordText = s.toString(); }
        });
        pwdEtRef = et1;
        pwdCard.addView(et1);

        EditText et2 = new EditText(this);
        et2.setSingleLine(true);
        et2.setInputType(inputType);
        et2.setText(confirmText);
        et2.setHint("ยืนยันรหัสผ่านอีกครั้ง");
        et2.setTextColor(TEXT_PRIMARY);
        et2.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14f);
        et2.setBackground(LiquidGlass.surface(this, 10, true, 0, false));
        et2.setPadding(dp(12), dp(10), dp(12), dp(10));
        et2.addTextChangedListener(new TextWatcher() {
            @Override public void beforeTextChanged(CharSequence s, int start, int count, int after) {}
            @Override public void onTextChanged(CharSequence s, int start, int before, int count) {}
            @Override public void afterTextChanged(Editable s) { confirmText = s.toString(); }
        });
        confirmEtRef = et2;
        pwdCard.addView(et2);

        contentContainer.addView(pwdCard);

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
            progTv.setText(String.format(Locale.US, "กำลังเข้ารหัสหน้า %d / %d...", progDone, progTotal));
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
                    this, R.drawable.ic_shield_lock, "ตั้งรหัสผ่าน PDF",
                    ACCENT_INDIGO, Color.WHITE, v -> startProtectPdf());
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
        } else if (requestCode == REQ_SAVE_PDF) {
            saveOutputToUri(data.getData());
        }
    }

    private void importPdf(Uri uri) {
        outputPdfFile = null;
        executor.execute(() -> {
            try {
                String name = queryDisplayName(uri, "document.pdf");
                File cache = new File(getCacheDir(), "protect_src.pdf");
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
                    renderUi();
                });
            } catch (Exception e) {
                mainHandler.post(() -> Toast.makeText(this, "เปิด PDF ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    private void startProtectPdf() {
        if (isProcessing || sourcePdfFile == null) return;
        if (!ProEntitlementManager.isPro(this)) {
            ProEntitlementManager.showProUpgradeBottomSheet(
                    this,
                    "ตั้งรหัสผ่านป้องกันไฟล์ PDF 128-bit สำหรับผู้ใช้ Pro",
                    null);
            return;
        }
        if (pwdEtRef != null) passwordText = pwdEtRef.getText().toString();
        if (confirmEtRef != null) confirmText = confirmEtRef.getText().toString();

        if (passwordText.length() < 4) {
            Toast.makeText(this, "กรุณาตั้งรหัสผ่านอย่างน้อย 4 ตัวอักษร", Toast.LENGTH_SHORT).show();
            return;
        }
        if (!passwordText.equals(confirmText)) {
            Toast.makeText(this, "รหัสผ่านทั้งสองช่องไม่ตรงกัน", Toast.LENGTH_SHORT).show();
            return;
        }

        List<PdfImageBuilder.PdfPageSpec> specs = new ArrayList<>(sourcePageCount);
        for (int p = 0; p < sourcePageCount; p++) {
            specs.add(new PdfImageBuilder.PdfPageSpec(sourcePdfFile, p));
        }

        final String pwd = passwordText;
        isProcessing = true;
        progDone = 0;
        progTotal = specs.size();
        outputPdfFile = null;
        renderUi();

        String ts = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
        File outFile = new File(OcrShareProvider.getSharedDir(this), "QDoc_Protected_" + ts + ".pdf");
        executor.execute(() -> {
            try {
                PdfImageBuilder.buildProtectedPdfFromPdfPages(specs, 1800, 86, pwd, outFile, (done, total) ->
                        mainHandler.post(() -> {
                            progDone = done;
                            progTotal = total;
                            renderUi();
                        }));
                RecentDocsStore.record(this, outFile.getName(), "ตั้งรหัส PDF", outFile,
                        "application/pdf", String.format(Locale.US, "%d หน้า · ล็อกรหัสผ่าน", specs.size()), "");
                mainHandler.post(() -> {
                    isProcessing = false;
                    outputPdfFile = outFile;
                    renderUi();
                });
            } catch (Exception e) {
                mainHandler.post(() -> {
                    isProcessing = false;
                    Toast.makeText(this, "ตั้งรหัส PDF ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show();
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
