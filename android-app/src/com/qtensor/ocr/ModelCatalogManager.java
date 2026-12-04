package com.qtensor.ocr;

import android.content.Context;
import android.content.SharedPreferences;
import android.net.Uri;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;

public final class ModelCatalogManager {

    public enum ModelKind {
        OCR_TEXT,
        OCR_MARKDOWN,
        HYBRID_FUSION
    }

    public static final String ASSET_TEXT_QOCR = "models/openthai22_text.qocr";
    public static final String FILE_TEXT_QOCR = "openthai22_text.qocr";
    public static final String ASSET_NLP_QNLP = "models/openthai20_nlp_lite.qnlp";
    public static final String FILE_NLP_QNLP = "openthai20_nlp_lite.qnlp";
    public static final String ASSET_LAYOUT_QLAYOUT = "models/pp_doclayout_m.qlayout";
    public static final String FILE_LAYOUT_QLAYOUT = "pp_doclayout_m.qlayout";
    public static final String ASSET_TABLE_QTABLE = "models/slanet_plus.qtable";
    public static final String FILE_TABLE_QTABLE = "slanet_plus.qtable";
    public static final String FILE_MD_QOCRMD = "openthai22_markdown_q4.qocrmd";
    public static final String FILE_MD_QTOK = "openthai22_markdown.qtok";

    private static final String PREFS = "qtensor_ocr_prefs";
    private static final String KEY_ACTIVE_KIND = "active_kind";

    private final Context ctx;
    private final File modelsDir;

    public ModelCatalogManager(Context ctx) {
        this.ctx = ctx.getApplicationContext();
        File ext = this.ctx.getExternalFilesDir("models");
        this.modelsDir = (ext != null) ? ext : new File(this.ctx.getFilesDir(), "models");
        if (!this.modelsDir.exists()) {
            this.modelsDir.mkdirs();
        }
    }

    public File getModelsDir() {
        return modelsDir;
    }

    public File findFile(String fileName) {
        File local = new File(modelsDir, fileName);
        if (local.exists() && local.length() > 1024) return local;
        File tmp = new File("/data/local/tmp/qtensor-ocr/" + fileName);
        if (tmp.exists() && tmp.canRead() && tmp.length() > 1024) return tmp;
        return local;
    }

    public boolean isTextInstalled() {
        File f = findFile(FILE_TEXT_QOCR);
        return f.exists() && f.length() > 1024;
    }

    public boolean isNlpInstalled() {
        File f = findFile(FILE_NLP_QNLP);
        return f.exists() && f.length() > 1024L * 1024L;
    }

    public boolean isLayoutInstalled() {
        File f = findFile(FILE_LAYOUT_QLAYOUT);
        return f.exists() && f.length() > 1024L * 1024L;
    }

    public boolean isTableInstalled() {
        File f = findFile(FILE_TABLE_QTABLE);
        return f.exists() && f.length() > 1024L * 1024L;
    }

    public boolean isAllBundledInstalled() {
        return isTextInstalled() && isNlpInstalled() && isLayoutInstalled() && isTableInstalled();
    }

    public boolean isMarkdownInstalled() {
        File fMd = findFile(FILE_MD_QOCRMD);
        File fTok = findFile(FILE_MD_QTOK);
        return fMd.exists() && fMd.length() > 1024 && fTok.exists() && fTok.length() > 1024;
    }

    public boolean isHybridInstalled() {
        return isTextInstalled() && isMarkdownInstalled();
    }

    public boolean hasMarkdownModelOnly() {
        File fMd = findFile(FILE_MD_QOCRMD);
        return fMd.exists() && fMd.length() > 1024;
    }

    public boolean hasMarkdownTokOnly() {
        File fTok = findFile(FILE_MD_QTOK);
        return fTok.exists() && fTok.length() > 1024;
    }

    public ModelKind getPreferredKind() {
        return ModelKind.HYBRID_FUSION;
    }

    public void setPreferredKind(ModelKind kind) {
        ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .edit()
                .putString(KEY_ACTIVE_KIND, kind.name())
                .apply();
    }

    public File installBundledTextModel() throws IOException {
        return installBundledAsset(ASSET_TEXT_QOCR, FILE_TEXT_QOCR);
    }

    public File installBundledNlpModel() throws IOException {
        File existing = findFile(FILE_NLP_QNLP);
        if (existing.exists() && existing.length() > 1024L * 1024L) {
            return existing;
        }
        try {
            return installBundledAssetToDir(modelsDir, ASSET_NLP_QNLP, FILE_NLP_QNLP);
        } catch (IOException e) {
            File internalDir = new File(ctx.getFilesDir(), "models");
            if (!internalDir.exists()) internalDir.mkdirs();
            return installBundledAssetToDir(internalDir, ASSET_NLP_QNLP, FILE_NLP_QNLP);
        }
    }

    public File installBundledLayoutModel() throws IOException {
        File existing = findFile(FILE_LAYOUT_QLAYOUT);
        if (existing.exists() && existing.length() > 1024L * 1024L) {
            return existing;
        }
        try {
            return installBundledAssetToDir(modelsDir, ASSET_LAYOUT_QLAYOUT, FILE_LAYOUT_QLAYOUT);
        } catch (IOException e) {
            File internalDir = new File(ctx.getFilesDir(), "models");
            if (!internalDir.exists()) internalDir.mkdirs();
            return installBundledAssetToDir(internalDir, ASSET_LAYOUT_QLAYOUT, FILE_LAYOUT_QLAYOUT);
        }
    }

    public File installBundledTableModel() throws IOException {
        File existing = findFile(FILE_TABLE_QTABLE);
        if (existing.exists() && existing.length() > 1024L * 1024L) {
            return existing;
        }
        try {
            return installBundledAssetToDir(modelsDir, ASSET_TABLE_QTABLE, FILE_TABLE_QTABLE);
        } catch (IOException e) {
            File internalDir = new File(ctx.getFilesDir(), "models");
            if (!internalDir.exists()) internalDir.mkdirs();
            return installBundledAssetToDir(internalDir, ASSET_TABLE_QTABLE, FILE_TABLE_QTABLE);
        }
    }

    private File installBundledAsset(String assetPath, String fileName) throws IOException {
        return installBundledAssetToDir(modelsDir, assetPath, fileName);
    }

    private File installBundledAssetToDir(File targetDir, String assetPath, String fileName) throws IOException {
        if (!targetDir.exists()) targetDir.mkdirs();
        File dst = new File(targetDir, fileName);
        if (dst.exists() && dst.length() > 1024 && !fileName.equals(FILE_TEXT_QOCR)) {
            return dst;
        }
        File tmp = new File(targetDir, fileName + ".tmp");
        try (InputStream in = ctx.getAssets().open(assetPath);
             FileOutputStream out = new FileOutputStream(tmp)) {
            byte[] buf = new byte[65536];
            int n;
            while ((n = in.read(buf)) > 0) {
                out.write(buf, 0, n);
            }
            out.flush();
        }
        if (dst.exists()) dst.delete();
        if (!tmp.renameTo(dst)) {
            throw new IOException("Cannot finalize " + dst.getAbsolutePath());
        }
        return dst;
    }

    public File importFromUri(Uri uri, String targetFileName) throws IOException {
        File dst = new File(modelsDir, targetFileName);
        File tmp = new File(modelsDir, targetFileName + ".tmp");
        try (InputStream in = ctx.getContentResolver().openInputStream(uri);
             FileOutputStream out = new FileOutputStream(tmp)) {
            if (in == null) throw new IOException("Cannot open selected file");
            byte[] buf = new byte[131072];
            int n;
            while ((n = in.read(buf)) > 0) {
                out.write(buf, 0, n);
            }
            out.flush();
        }
        if (dst.exists()) dst.delete();
        if (!tmp.renameTo(dst)) {
            throw new IOException("Cannot save imported file");
        }
        return dst;
    }
}
