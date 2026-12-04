package com.qtensor.ocr;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Calendar;
import java.util.List;
import java.util.Locale;
import java.util.UUID;

/**
 * Persistent 100% offline Personal Vault storing:
 * - Saved ID Cards (cropped front/back bitmaps for reuse across transactions)
 * - Saved Signatures (named transparent PNG signatures + default selection)
 * - Thai Buddhist-era date formatting helper
 */
public final class PersonalVaultStore {

    private static final String VAULT_JSON = "personal_vault.json";
    private static final String LEGACY_SIG_FILE = "saved_signature.png";
    private static final String PREFS_SECURITY = "personal_vault_security";
    private static final String KEY_LOCK_ENABLED = "vault_lock_enabled";
    private static final Object LOCK = new Object();

    public static final class SavedCard {
        public final String id;
        public final String name;
        public final String frontPath;
        public final String backPath;
        public final long updatedMs;

        public SavedCard(String id, String name, String frontPath, String backPath, long updatedMs) {
            this.id = id;
            this.name = name;
            this.frontPath = frontPath;
            this.backPath = backPath;
            this.updatedMs = updatedMs;
        }
    }

    public static final class SavedSignature {
        public final String id;
        public final String name;
        public final String imagePath;
        public final boolean isDefault;
        public final long createdMs;

        public SavedSignature(String id, String name, String imagePath, boolean isDefault, long createdMs) {
            this.id = id;
            this.name = name;
            this.imagePath = imagePath;
            this.isDefault = isDefault;
            this.createdMs = createdMs;
        }
    }

    private static final class VaultData {
        final List<SavedCard> cards = new ArrayList<>();
        final List<SavedSignature> sigs = new ArrayList<>();
    }

    private PersonalVaultStore() {}

    public static boolean isVaultLockEnabled(Context ctx) {
        if (ctx == null) return false;
        return ctx.getApplicationContext()
                .getSharedPreferences(PREFS_SECURITY, Context.MODE_PRIVATE)
                .getBoolean(KEY_LOCK_ENABLED, false);
    }

    public static void setVaultLockEnabled(Context ctx, boolean enabled) {
        if (ctx == null) return;
        ctx.getApplicationContext()
                .getSharedPreferences(PREFS_SECURITY, Context.MODE_PRIVATE)
                .edit()
                .putBoolean(KEY_LOCK_ENABLED, enabled)
                .apply();
    }

    public static String todayThaiDate() {
        Calendar cal = Calendar.getInstance();
        int day = cal.get(Calendar.DAY_OF_MONTH);
        int month = cal.get(Calendar.MONTH) + 1;
        int yearBe = cal.get(Calendar.YEAR) + 543;
        return String.format(Locale.US, "%02d/%02d/%04d", day, month, yearBe);
    }

    private static File getCardsDir(Context ctx) {
        File d = new File(new File(ctx.getFilesDir(), "vault"), "cards");
        if (!d.exists()) d.mkdirs();
        return d;
    }

    private static File getSigsDir(Context ctx) {
        File d = new File(new File(ctx.getFilesDir(), "vault"), "sigs");
        if (!d.exists()) d.mkdirs();
        return d;
    }

    public static boolean canSaveMoreCards(Context ctx) {
        if (ProEntitlementManager.isPro(ctx)) return true;
        return loadCards(ctx).size() < ProEntitlementManager.TRIAL_MAX_SAVED_CARDS;
    }

    public static boolean canSaveMoreSignatures(Context ctx) {
        if (ProEntitlementManager.isPro(ctx)) return true;
        return loadSignatures(ctx).size() < ProEntitlementManager.TRIAL_MAX_SAVED_SIGS;
    }

    public static SavedCard saveCard(Context ctx, String name, Bitmap frontBmp, Bitmap backBmp) {
        if (ctx == null || (frontBmp == null && backBmp == null)) return null;
        synchronized (LOCK) {
            VaultData v = loadData(ctx);
            String id = UUID.randomUUID().toString().substring(0, 8);
            String safeName = (name != null && !name.trim().isEmpty())
                    ? name.trim() : ("บัตร #" + (v.cards.size() + 1));

            String fPath = "";
            String bPath = "";
            File dir = getCardsDir(ctx);
            if (frontBmp != null && !frontBmp.isRecycled()) {
                File ff = new File(dir, "card_" + id + "_front.jpg");
                try (FileOutputStream fos = new FileOutputStream(ff)) {
                    frontBmp.compress(Bitmap.CompressFormat.JPEG, 94, fos);
                    fos.flush();
                    fPath = ff.getAbsolutePath();
                } catch (Exception ignored) {}
            }
            if (backBmp != null && !backBmp.isRecycled()) {
                File bf = new File(dir, "card_" + id + "_back.jpg");
                try (FileOutputStream fos = new FileOutputStream(bf)) {
                    backBmp.compress(Bitmap.CompressFormat.JPEG, 94, fos);
                    fos.flush();
                    bPath = bf.getAbsolutePath();
                } catch (Exception ignored) {}
            }

            SavedCard card = new SavedCard(id, safeName, fPath, bPath, System.currentTimeMillis());
            v.cards.add(0, card);
            saveData(ctx, v);
            return card;
        }
    }

    public static List<SavedCard> loadCards(Context ctx) {
        if (ctx == null) return new ArrayList<>();
        synchronized (LOCK) {
            return new ArrayList<>(loadData(ctx).cards);
        }
    }

    public static SavedCard findCardById(Context ctx, String id) {
        if (ctx == null || id == null || id.isEmpty()) return null;
        synchronized (LOCK) {
            for (SavedCard c : loadData(ctx).cards) {
                if (id.equals(c.id)) return c;
            }
            return null;
        }
    }

    public static void deleteCard(Context ctx, String id) {
        if (ctx == null || id == null) return;
        synchronized (LOCK) {
            VaultData v = loadData(ctx);
            for (int i = v.cards.size() - 1; i >= 0; i--) {
                SavedCard c = v.cards.get(i);
                if (id.equals(c.id)) {
                    deleteQuietly(c.frontPath);
                    deleteQuietly(c.backPath);
                    v.cards.remove(i);
                }
            }
            saveData(ctx, v);
        }
    }

    public static SavedSignature saveSignature(Context ctx, String name, Bitmap sigBmp) {
        if (ctx == null || sigBmp == null || sigBmp.isRecycled()) return null;
        synchronized (LOCK) {
            VaultData v = loadData(ctx);
            String id = UUID.randomUUID().toString().substring(0, 8);
            String safeName = (name != null && !name.trim().isEmpty())
                    ? name.trim() : ("ลายเซ็น #" + (v.sigs.size() + 1));

            File sf = new File(getSigsDir(ctx), "sig_" + id + ".png");
            try (FileOutputStream fos = new FileOutputStream(sf)) {
                sigBmp.compress(Bitmap.CompressFormat.PNG, 100, fos);
                fos.flush();
            } catch (Exception ignored) {}

            // Sync legacy saved_signature.png as current default
            File legacy = new File(ctx.getFilesDir(), LEGACY_SIG_FILE);
            try (FileOutputStream fos = new FileOutputStream(legacy)) {
                sigBmp.compress(Bitmap.CompressFormat.PNG, 100, fos);
                fos.flush();
            } catch (Exception ignored) {}

            for (int i = 0; i < v.sigs.size(); i++) {
                SavedSignature s = v.sigs.get(i);
                v.sigs.set(i, new SavedSignature(s.id, s.name, s.imagePath, false, s.createdMs));
            }
            SavedSignature created = new SavedSignature(id, safeName, sf.getAbsolutePath(), true, System.currentTimeMillis());
            v.sigs.add(0, created);
            saveData(ctx, v);
            return created;
        }
    }

    public static List<SavedSignature> loadSignatures(Context ctx) {
        if (ctx == null) return new ArrayList<>();
        synchronized (LOCK) {
            VaultData v = loadData(ctx);
            if (v.sigs.isEmpty()) {
                File legacy = new File(ctx.getFilesDir(), LEGACY_SIG_FILE);
                if (legacy.exists() && legacy.length() > 0) {
                    Bitmap b = BitmapFactory.decodeFile(legacy.getAbsolutePath());
                    if (b != null) {
                        SavedSignature migrated = saveSignature(ctx, "ลายเซ็นหลัก", b);
                        b.recycle();
                        if (migrated != null) {
                            List<SavedSignature> one = new ArrayList<>();
                            one.add(migrated);
                            return one;
                        }
                    }
                }
            }
            return new ArrayList<>(v.sigs);
        }
    }

    public static Bitmap getDefaultSignatureBitmap(Context ctx) {
        List<SavedSignature> list = loadSignatures(ctx);
        for (SavedSignature s : list) {
            if (s.isDefault && !s.imagePath.isEmpty()) {
                File f = new File(s.imagePath);
                if (f.exists()) {
                    Bitmap b = BitmapFactory.decodeFile(f.getAbsolutePath());
                    if (b != null) return b;
                }
            }
        }
        for (SavedSignature s : list) {
            if (!s.imagePath.isEmpty()) {
                File f = new File(s.imagePath);
                if (f.exists()) {
                    Bitmap b = BitmapFactory.decodeFile(f.getAbsolutePath());
                    if (b != null) return b;
                }
            }
        }
        return null;
    }

    public static void setDefaultSignature(Context ctx, String id) {
        if (ctx == null || id == null) return;
        synchronized (LOCK) {
            VaultData v = loadData(ctx);
            for (int i = 0; i < v.sigs.size(); i++) {
                SavedSignature s = v.sigs.get(i);
                boolean def = id.equals(s.id);
                v.sigs.set(i, new SavedSignature(s.id, s.name, s.imagePath, def, s.createdMs));
                if (def && !s.imagePath.isEmpty()) {
                    File src = new File(s.imagePath);
                    if (src.exists()) {
                        Bitmap b = BitmapFactory.decodeFile(src.getAbsolutePath());
                        if (b != null) {
                            try (FileOutputStream fos = new FileOutputStream(new File(ctx.getFilesDir(), LEGACY_SIG_FILE))) {
                                b.compress(Bitmap.CompressFormat.PNG, 100, fos);
                                fos.flush();
                            } catch (Exception ignored) {}
                            b.recycle();
                        }
                    }
                }
            }
            saveData(ctx, v);
        }
    }

    public static void deleteSignature(Context ctx, String id) {
        if (ctx == null || id == null) return;
        synchronized (LOCK) {
            VaultData v = loadData(ctx);
            boolean deletedWasDefault = false;
            for (int i = v.sigs.size() - 1; i >= 0; i--) {
                SavedSignature s = v.sigs.get(i);
                if (id.equals(s.id)) {
                    if (s.isDefault) deletedWasDefault = true;
                    deleteQuietly(s.imagePath);
                    v.sigs.remove(i);
                }
            }
            if (v.sigs.isEmpty()) {
                deleteQuietly(new File(ctx.getFilesDir(), LEGACY_SIG_FILE).getAbsolutePath());
            } else if (deletedWasDefault) {
                SavedSignature first = v.sigs.get(0);
                v.sigs.set(0, new SavedSignature(first.id, first.name, first.imagePath, true, first.createdMs));
            }
            saveData(ctx, v);
        }
    }

    private static void deleteQuietly(String path) {
        if (path == null || path.isEmpty()) return;
        try {
            File f = new File(path);
            if (f.exists()) f.delete();
        } catch (Exception ignored) {}
    }

    private static VaultData loadData(Context ctx) {
        VaultData v = new VaultData();
        File f = new File(ctx.getFilesDir(), VAULT_JSON);
        if (!f.exists() || f.length() == 0) return v;
        try (FileInputStream in = new FileInputStream(f);
             ByteArrayOutputStream baos = new ByteArrayOutputStream()) {
            byte[] buf = new byte[16384];
            int n;
            while ((n = in.read(buf)) > 0) baos.write(buf, 0, n);
            JSONObject root = new JSONObject(new String(baos.toByteArray(), StandardCharsets.UTF_8));
            JSONArray cardsArr = root.optJSONArray("cards");
            if (cardsArr != null) {
                for (int i = 0; i < cardsArr.length(); i++) {
                    JSONObject o = cardsArr.optJSONObject(i);
                    if (o == null) continue;
                    v.cards.add(new SavedCard(
                            o.optString("id", ""),
                            o.optString("name", "บัตร"),
                            o.optString("frontPath", ""),
                            o.optString("backPath", ""),
                            o.optLong("updatedMs", 0L)));
                }
            }
            JSONArray sigsArr = root.optJSONArray("sigs");
            if (sigsArr != null) {
                for (int i = 0; i < sigsArr.length(); i++) {
                    JSONObject o = sigsArr.optJSONObject(i);
                    if (o == null) continue;
                    v.sigs.add(new SavedSignature(
                            o.optString("id", ""),
                            o.optString("name", "ลายเซ็น"),
                            o.optString("imagePath", ""),
                            o.optBoolean("isDefault", false),
                            o.optLong("createdMs", 0L)));
                }
            }
        } catch (Exception ignored) {}
        return v;
    }

    private static void saveData(Context ctx, VaultData v) {
        try {
            JSONObject root = new JSONObject();
            JSONArray cardsArr = new JSONArray();
            for (SavedCard c : v.cards) {
                JSONObject o = new JSONObject();
                o.put("id", c.id);
                o.put("name", c.name);
                o.put("frontPath", c.frontPath);
                o.put("backPath", c.backPath);
                o.put("updatedMs", c.updatedMs);
                cardsArr.put(o);
            }
            JSONArray sigsArr = new JSONArray();
            for (SavedSignature s : v.sigs) {
                JSONObject o = new JSONObject();
                o.put("id", s.id);
                o.put("name", s.name);
                o.put("imagePath", s.imagePath);
                o.put("isDefault", s.isDefault);
                o.put("createdMs", s.createdMs);
                sigsArr.put(o);
            }
            root.put("cards", cardsArr);
            root.put("sigs", sigsArr);
            File f = new File(ctx.getFilesDir(), VAULT_JSON);
            try (FileOutputStream fos = new FileOutputStream(f)) {
                fos.write(root.toString().getBytes(StandardCharsets.UTF_8));
                fos.flush();
            }
        } catch (Exception ignored) {}
    }
}
