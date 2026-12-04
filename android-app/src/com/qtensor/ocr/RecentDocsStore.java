package com.qtensor.ocr;

import android.content.Context;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;

/**
 * Lightweight local JSON store for Recent Documents & Full-Text Search history.
 * Thread-safe and 100% offline in app-private storage.
 */
public final class RecentDocsStore {

    private static final String FILE_NAME = "recent_docs.json";
    private static final int MAX_ENTRIES = 50;
    private static final int MAX_SEARCH_CHARS = 4000;
    private static final Object LOCK = new Object();

    public static final class Entry {
        public final String id;
        public final String title;
        public final String toolType;
        public final String filePath;
        public final String mimeType;
        public final String summary;
        public final String searchText;
        public final long timestampMs;

        public Entry(String id, String title, String toolType, String filePath,
                     String mimeType, String summary, String searchText, long timestampMs) {
            this.id = id;
            this.title = title;
            this.toolType = toolType;
            this.filePath = filePath;
            this.mimeType = mimeType;
            this.summary = summary;
            this.searchText = searchText;
            this.timestampMs = timestampMs;
        }
    }

    private RecentDocsStore() {}

    public static void record(Context ctx,
                              String title,
                              String toolType,
                              File file,
                              String mimeType,
                              String summary,
                              String searchText) {
        if (ctx == null) return;
        synchronized (LOCK) {
            List<Entry> list = loadInternal(ctx);
            String path = (file != null) ? file.getAbsolutePath() : "";
            if (!path.isEmpty()) {
                for (int i = list.size() - 1; i >= 0; i--) {
                    if (path.equals(list.get(i).filePath)) {
                        list.remove(i);
                    }
                }
            }
            String safeTitle = (title != null && !title.trim().isEmpty()) ? title.trim() : "เอกสาร";
            String safeTool = (toolType != null && !toolType.trim().isEmpty()) ? toolType.trim() : "เอกสาร";
            String safeMime = (mimeType != null) ? mimeType : "application/octet-stream";
            String safeSum = (summary != null) ? summary : "";
            String safeSearch = (searchText != null) ? searchText.trim() : "";
            if (safeSearch.length() > MAX_SEARCH_CHARS) {
                safeSearch = safeSearch.substring(0, MAX_SEARCH_CHARS);
            }
            list.add(0, new Entry(
                    UUID.randomUUID().toString(),
                    safeTitle,
                    safeTool,
                    path,
                    safeMime,
                    safeSum,
                    safeSearch,
                    System.currentTimeMillis()
            ));
            while (list.size() > MAX_ENTRIES) {
                list.remove(list.size() - 1);
            }
            saveInternal(ctx, list);
        }
    }

    public static List<Entry> loadAll(Context ctx) {
        if (ctx == null) return new ArrayList<>();
        synchronized (LOCK) {
            return loadInternal(ctx);
        }
    }

    public static void deleteById(Context ctx, String id) {
        if (ctx == null || id == null) return;
        synchronized (LOCK) {
            List<Entry> list = loadInternal(ctx);
            for (int i = list.size() - 1; i >= 0; i--) {
                if (id.equals(list.get(i).id)) {
                    list.remove(i);
                }
            }
            saveInternal(ctx, list);
        }
    }

    public static void clearAll(Context ctx) {
        if (ctx == null) return;
        synchronized (LOCK) {
            File f = new File(ctx.getFilesDir(), FILE_NAME);
            if (f.exists()) f.delete();
        }
    }

    private static List<Entry> loadInternal(Context ctx) {
        List<Entry> out = new ArrayList<>();
        File f = new File(ctx.getFilesDir(), FILE_NAME);
        if (!f.exists() || f.length() == 0) return out;
        try (FileInputStream in = new FileInputStream(f);
             ByteArrayOutputStream baos = new ByteArrayOutputStream()) {
            byte[] buf = new byte[16384];
            int n;
            while ((n = in.read(buf)) > 0) baos.write(buf, 0, n);
            JSONArray arr = new JSONArray(new String(baos.toByteArray(), StandardCharsets.UTF_8));
            for (int i = 0; i < arr.length(); i++) {
                JSONObject o = arr.optJSONObject(i);
                if (o == null) continue;
                out.add(new Entry(
                        o.optString("id", ""),
                        o.optString("title", "เอกสาร"),
                        o.optString("toolType", "เอกสาร"),
                        o.optString("filePath", ""),
                        o.optString("mimeType", "application/octet-stream"),
                        o.optString("summary", ""),
                        o.optString("searchText", ""),
                        o.optLong("timestampMs", 0L)
                ));
            }
        } catch (Exception ignored) {}
        return out;
    }

    private static void saveInternal(Context ctx, List<Entry> list) {
        try {
            JSONArray arr = new JSONArray();
            for (Entry e : list) {
                JSONObject o = new JSONObject();
                o.put("id", e.id);
                o.put("title", e.title);
                o.put("toolType", e.toolType);
                o.put("filePath", e.filePath);
                o.put("mimeType", e.mimeType);
                o.put("summary", e.summary);
                o.put("searchText", e.searchText);
                o.put("timestampMs", e.timestampMs);
                arr.put(o);
            }
            File f = new File(ctx.getFilesDir(), FILE_NAME);
            try (FileOutputStream fos = new FileOutputStream(f)) {
                fos.write(arr.toString().getBytes(StandardCharsets.UTF_8));
                fos.flush();
            }
        } catch (Exception ignored) {}
    }
}
