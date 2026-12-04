package com.qtensor.ocr;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.pdf.PdfRenderer;
import android.media.ExifInterface;
import android.net.Uri;
import android.os.ParcelFileDescriptor;

import java.io.BufferedOutputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Pure Java minimal PDF 1.4 writer embedding JPEG streams directly (/Filter /DCTDecode).
 * Zero external dependencies and constant low RAM usage (processes one image at a time).
 */
public final class PdfImageBuilder {

    public enum PageMode {
        A4_FIT,
        ORIGINAL_SIZE
    }

    public static final class ImageItem {
        public final Uri uri;
        public final String name;
        public int rotationDeg;

        public ImageItem(Uri uri, String name, int rotationDeg) {
            this.uri = uri;
            this.name = (name != null && !name.trim().isEmpty()) ? name : "image.jpg";
            this.rotationDeg = ((rotationDeg % 360) + 360) % 360;
        }
    }

    public interface ProgressListener {
        void onProgress(int done, int total);
    }

    public interface BitmapPageRenderer {
        Bitmap renderPage(int index) throws IOException;
    }

    public static final class PdfPageSpec {
        public final File pdfFile;
        public final int zeroBasedPage;
        public final int rotationDeg;

        public PdfPageSpec(File pdfFile, int zeroBasedPage) {
            this(pdfFile, zeroBasedPage, 0);
        }

        public PdfPageSpec(File pdfFile, int zeroBasedPage, int rotationDeg) {
            this.pdfFile = pdfFile;
            this.zeroBasedPage = zeroBasedPage;
            this.rotationDeg = ((rotationDeg % 360) + 360) % 360;
        }
    }

    private static final float A4_SHORT_PT = 595.28f;
    private static final float A4_LONG_PT = 841.89f;
    private static final float A4_MARGIN_PT = 20.0f;
    private static final int PDF_MAX_IMAGE_SIDE = 2480;
    private static final int PDF_JPEG_QUALITY = 90;

    private PdfImageBuilder() {}

    /** Decodes an EXIF-oriented, scaled-down bitmap suitable for thumbnails or PDF embedding. */
    public static Bitmap decodeOrientedBitmap(Context ctx, Uri uri, int maxSide, int extraRotationDeg) throws IOException {
        if (ctx == null || uri == null) throw new IOException("Invalid image URI");

        int exifRot = readExifRotationDegrees(ctx, uri);
        BitmapFactory.Options bounds = new BitmapFactory.Options();
        bounds.inJustDecodeBounds = true;
        try (InputStream in = ctx.getContentResolver().openInputStream(uri)) {
            if (in == null) throw new IOException("Cannot open image stream");
            BitmapFactory.decodeStream(in, null, bounds);
        }
        int srcW = bounds.outWidth;
        int srcH = bounds.outHeight;
        if (srcW <= 0 || srcH <= 0) {
            throw new IOException("Unsupported image format");
        }

        int sample = 1;
        int longest = Math.max(srcW, srcH);
        while (longest / sample > maxSide * 2) {
            sample *= 2;
        }

        BitmapFactory.Options dec = new BitmapFactory.Options();
        dec.inSampleSize = sample;
        dec.inPreferredConfig = Bitmap.Config.ARGB_8888;
        Bitmap raw;
        try (InputStream in = ctx.getContentResolver().openInputStream(uri)) {
            if (in == null) throw new IOException("Cannot open image stream");
            raw = BitmapFactory.decodeStream(in, null, dec);
        }
        if (raw == null) {
            throw new IOException("Failed to decode image");
        }

        int totalRot = ((exifRot + extraRotationDeg) % 360 + 360) % 360;
        int curW = raw.getWidth();
        int curH = raw.getHeight();
        int postW = (totalRot == 90 || totalRot == 270) ? curH : curW;
        int postH = (totalRot == 90 || totalRot == 270) ? curW : curH;
        float scale = 1.0f;
        int postLong = Math.max(postW, postH);
        if (postLong > maxSide) {
            scale = (float) maxSide / (float) postLong;
        }

        if (totalRot == 0 && scale >= 0.999f && !raw.hasAlpha()) {
            return raw;
        }

        Matrix m = new Matrix();
        if (totalRot != 0) {
            m.postRotate(totalRot);
        }
        if (scale < 0.999f) {
            m.postScale(scale, scale);
        }

        Bitmap transformed = Bitmap.createBitmap(raw, 0, 0, curW, curH, m, true);
        if (transformed != raw) {
            raw.recycle();
        }
        if (!transformed.hasAlpha()) {
            return transformed;
        }
        // Flatten alpha over white paper before JPEG compression so transparent PNGs stay clean.
        Bitmap white = Bitmap.createBitmap(transformed.getWidth(), transformed.getHeight(), Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(white);
        canvas.drawColor(Color.WHITE);
        canvas.drawBitmap(transformed, 0f, 0f, null);
        transformed.recycle();
        return white;
    }

    public static int readExifRotationDegrees(Context ctx, Uri uri) {
        try (InputStream in = ctx.getContentResolver().openInputStream(uri)) {
            if (in == null) return 0;
            ExifInterface exif = new ExifInterface(in);
            int ori = exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL);
            if (ori == ExifInterface.ORIENTATION_ROTATE_90) return 90;
            if (ori == ExifInterface.ORIENTATION_ROTATE_180) return 180;
            if (ori == ExifInterface.ORIENTATION_ROTATE_270) return 270;
        } catch (Exception ignored) {}
        return 0;
    }

    private static final class PagePayload {
        byte[] jpegBytes;
        int imgW;
        int imgH;
        float pageW;
        float pageH;
        float drawW;
        float drawH;
        float drawX;
        float drawY;
    }

    private interface PageProducer {
        void produce(int index, ByteArrayOutputStream jpegBuf, PagePayload out) throws IOException;
    }

    /** Streams each image into a compact PDF 1.4 file containing JPEG XObjects. */
    public static void buildPdf(Context ctx,
                                List<ImageItem> items,
                                PageMode mode,
                                File outFile,
                                ProgressListener listener) throws IOException {
        if (items == null || items.isEmpty()) {
            throw new IOException("No images selected");
        }
        streamPdfPages(items.size(), outFile, listener, (i, jpegBuf, p) -> {
            ImageItem item = items.get(i);
            Bitmap bmp = decodeOrientedBitmap(ctx, item.uri, PDF_MAX_IMAGE_SIDE, item.rotationDeg);
            int imgW = Math.max(1, bmp.getWidth());
            int imgH = Math.max(1, bmp.getHeight());
            jpegBuf.reset();
            bmp.compress(Bitmap.CompressFormat.JPEG, PDF_JPEG_QUALITY, jpegBuf);
            bmp.recycle();

            p.jpegBytes = jpegBuf.toByteArray();
            p.imgW = imgW;
            p.imgH = imgH;
            if (mode == PageMode.ORIGINAL_SIZE) {
                p.pageW = A4_SHORT_PT;
                p.pageH = A4_SHORT_PT * ((float) imgH / (float) imgW);
                p.drawW = p.pageW;
                p.drawH = p.pageH;
                p.drawX = 0f;
                p.drawY = 0f;
            } else {
                boolean landscape = imgW > imgH * 1.12f;
                p.pageW = landscape ? A4_LONG_PT : A4_SHORT_PT;
                p.pageH = landscape ? A4_SHORT_PT : A4_LONG_PT;
                float availW = p.pageW - 2f * A4_MARGIN_PT;
                float availH = p.pageH - 2f * A4_MARGIN_PT;
                float scale = Math.min(availW / imgW, availH / imgH);
                p.drawW = imgW * scale;
                p.drawH = imgH * scale;
                p.drawX = (p.pageW - p.drawW) * 0.5f;
                p.drawY = (p.pageH - p.drawH) * 0.5f;
            }
        });
    }

    /** Streams selected pages from one or more PDF files (for Merge, Split, Compress). */
    public static void buildPdfFromPdfPages(List<PdfPageSpec> specs,
                                            int maxSide,
                                            int jpegQuality,
                                            File outFile,
                                            ProgressListener listener) throws IOException {
        buildPdfFromPdfPagesInternal(specs, maxSide, jpegQuality, null, outFile, listener);
    }

    /** Creates an RC4-128 password-protected PDF from existing PDF pages. */
    public static void buildProtectedPdfFromPdfPages(List<PdfPageSpec> specs,
                                                     int maxSide,
                                                     int jpegQuality,
                                                     String userPassword,
                                                     File outFile,
                                                     ProgressListener listener) throws IOException {
        PdfEncryption enc = new PdfEncryption(userPassword, userPassword);
        buildPdfFromPdfPagesInternal(specs, maxSide, jpegQuality, enc, outFile, listener);
    }

    private static void buildPdfFromPdfPagesInternal(List<PdfPageSpec> specs,
                                                     int maxSide,
                                                     int jpegQuality,
                                                     PdfEncryption encryption,
                                                     File outFile,
                                                     ProgressListener listener) throws IOException {
        if (specs == null || specs.isEmpty()) {
            throw new IOException("No PDF pages selected");
        }
        final int clampedMaxSide = Math.max(400, maxSide);
        final int clampedQ = Math.max(30, Math.min(96, jpegQuality));
        final ParcelFileDescriptor[] curPfd = new ParcelFileDescriptor[]{null};
        final PdfRenderer[] curRenderer = new PdfRenderer[]{null};
        final File[] curFile = new File[]{null};

        try {
            streamPdfPages(specs.size(), outFile, listener, encryption, (i, jpegBuf, outPayload) -> {
                PdfPageSpec spec = specs.get(i);
                if (spec.pdfFile == null || !spec.pdfFile.exists()) {
                    throw new IOException("Missing source PDF file");
                }
                if (curFile[0] == null || !curFile[0].equals(spec.pdfFile)) {
                    if (curRenderer[0] != null) {
                        curRenderer[0].close();
                        curRenderer[0] = null;
                    }
                    if (curPfd[0] != null) {
                        curPfd[0].close();
                        curPfd[0] = null;
                    }
                    curPfd[0] = ParcelFileDescriptor.open(spec.pdfFile, ParcelFileDescriptor.MODE_READ_ONLY);
                    curRenderer[0] = new PdfRenderer(curPfd[0]);
                    curFile[0] = spec.pdfFile;
                }
                if (spec.zeroBasedPage < 0 || spec.zeroBasedPage >= curRenderer[0].getPageCount()) {
                    throw new IOException("Page index out of range: " + (spec.zeroBasedPage + 1));
                }
                try (PdfRenderer.Page page = curRenderer[0].openPage(spec.zeroBasedPage)) {
                    float pw = Math.max(72f, page.getWidth());
                    float ph = Math.max(72f, page.getHeight());
                    float scale = (float) clampedMaxSide / Math.max(1f, Math.max(pw, ph));
                    int rw = Math.max(64, Math.round(pw * scale));
                    int rh = Math.max(64, Math.round(ph * scale));
                    Bitmap bmp = Bitmap.createBitmap(rw, rh, Bitmap.Config.ARGB_8888);
                    bmp.eraseColor(Color.WHITE);
                    page.render(bmp, null, null, PdfRenderer.Page.RENDER_MODE_FOR_PRINT);

                    if (spec.rotationDeg != 0) {
                        Matrix rm = new Matrix();
                        rm.postRotate(spec.rotationDeg);
                        Bitmap rot = Bitmap.createBitmap(bmp, 0, 0, rw, rh, rm, true);
                        if (rot != bmp) bmp.recycle();
                        bmp = rot;
                        if (spec.rotationDeg == 90 || spec.rotationDeg == 270) {
                            float tmpP = pw;
                            pw = ph;
                            ph = tmpP;
                        }
                        rw = bmp.getWidth();
                        rh = bmp.getHeight();
                    }

                    jpegBuf.reset();
                    bmp.compress(Bitmap.CompressFormat.JPEG, clampedQ, jpegBuf);
                    bmp.recycle();

                    outPayload.jpegBytes = jpegBuf.toByteArray();
                    outPayload.imgW = rw;
                    outPayload.imgH = rh;
                    outPayload.pageW = pw;
                    outPayload.pageH = ph;
                    outPayload.drawW = pw;
                    outPayload.drawH = ph;
                    outPayload.drawX = 0f;
                    outPayload.drawY = 0f;
                }
            });
        } finally {
            if (curRenderer[0] != null) {
                try { curRenderer[0].close(); } catch (Exception ignored) {}
            }
            if (curPfd[0] != null) {
                try { curPfd[0].close(); } catch (Exception ignored) {}
            }
        }
    }

    /** Writes a fixed list of Bitmaps into a JPEG-backed PDF scaled to A4 width. */
    public static void writeBitmapsAsPdf(List<Bitmap> pages,
                                         int jpegQuality,
                                         File outFile,
                                         ProgressListener listener) throws IOException {
        if (pages == null || pages.isEmpty()) {
            throw new IOException("No bitmap pages provided");
        }
        streamRenderedBitmapsAsPdf(pages.size(), jpegQuality, outFile, listener, pages::get);
    }

    /** Streams dynamically rendered Bitmap pages (recycling each temporary page unless caller owns it). */
    public static void streamRenderedBitmapsAsPdf(int pageCount,
                                                  int jpegQuality,
                                                  File outFile,
                                                  ProgressListener listener,
                                                  BitmapPageRenderer renderer) throws IOException {
        if (pageCount <= 0 || renderer == null) {
            throw new IOException("No pages to write");
        }
        final int clampedQ = Math.max(30, Math.min(96, jpegQuality));
        streamPdfPages(pageCount, outFile, listener, (i, jpegBuf, outPayload) -> {
            Bitmap bmp = renderer.renderPage(i);
            if (bmp == null || bmp.isRecycled()) {
                throw new IOException("Null bitmap for page " + (i + 1));
            }
            int bw = Math.max(1, bmp.getWidth());
            int bh = Math.max(1, bmp.getHeight());
            jpegBuf.reset();
            bmp.compress(Bitmap.CompressFormat.JPEG, clampedQ, jpegBuf);

            boolean landscape = bw > bh * 1.12f;
            float pw = landscape ? A4_LONG_PT : A4_SHORT_PT;
            float ph = pw * ((float) bh / (float) bw);

            outPayload.jpegBytes = jpegBuf.toByteArray();
            outPayload.imgW = bw;
            outPayload.imgH = bh;
            outPayload.pageW = pw;
            outPayload.pageH = ph;
            outPayload.drawW = pw;
            outPayload.drawH = ph;
            outPayload.drawX = 0f;
            outPayload.drawY = 0f;
        });
    }

    private static void streamPdfPages(int pageCount,
                                       File outFile,
                                       ProgressListener listener,
                                       PageProducer producer) throws IOException {
        streamPdfPages(pageCount, outFile, listener, null, producer);
    }

    private static void streamPdfPages(int pageCount,
                                       File outFile,
                                       ProgressListener listener,
                                       PdfEncryption encryption,
                                       PageProducer producer) throws IOException {
        File parent = outFile.getParentFile();
        if (parent != null && !parent.exists()) {
            parent.mkdirs();
        }
        int baseObjs = 2 + pageCount * 3;
        int encObjId = (encryption != null) ? (baseObjs + 1) : -1;
        int totalObjs = (encryption != null) ? encObjId : baseObjs;
        long[] offsets = new long[totalObjs + 1];

        try (CountingOutputStream out = new CountingOutputStream(new BufferedOutputStream(new FileOutputStream(outFile), 65536))) {
            out.writeBytes("%PDF-1.4\n%\u00E2\u00E3\u00CF\u00D3\n");

            offsets[1] = out.bytesWritten();
            out.writeAscii("1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

            offsets[2] = out.bytesWritten();
            StringBuilder pagesObj = new StringBuilder();
            pagesObj.append("2 0 obj\n<< /Type /Pages /Kids [");
            for (int i = 0; i < pageCount; i++) {
                if (i > 0) pagesObj.append(' ');
                pagesObj.append(5 + i * 3).append(" 0 R");
            }
            pagesObj.append("] /Count ").append(pageCount).append(" >>\nendobj\n");
            out.writeAscii(pagesObj.toString());

            ByteArrayOutputStream jpegBuf = new ByteArrayOutputStream(256 * 1024);
            PagePayload p = new PagePayload();
            for (int i = 0; i < pageCount; i++) {
                producer.produce(i, jpegBuf, p);
                int imgObjId = 3 + i * 3;
                int contentObjId = 4 + i * 3;
                int pageObjId = 5 + i * 3;

                byte[] imgStream = (encryption != null)
                        ? encryption.encryptObjectBytes(imgObjId, p.jpegBytes)
                        : p.jpegBytes;
                offsets[imgObjId] = out.bytesWritten();
                out.writeAscii(String.format(Locale.US,
                        "%d 0 obj\n<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length %d >>\nstream\n",
                        imgObjId, p.imgW, p.imgH, imgStream.length));
                out.write(imgStream);
                out.writeAscii("\nendstream\nendobj\n");

                String streamBody = String.format(Locale.US,
                        "q\n%.2f 0 0 %.2f %.2f %.2f cm\n/Im0 Do\nQ\n",
                        p.drawW, p.drawH, p.drawX, p.drawY);
                byte[] plainStream = streamBody.getBytes(StandardCharsets.US_ASCII);
                byte[] contentStream = (encryption != null)
                        ? encryption.encryptObjectBytes(contentObjId, plainStream)
                        : plainStream;

                offsets[contentObjId] = out.bytesWritten();
                out.writeAscii(String.format(Locale.US,
                        "%d 0 obj\n<< /Length %d >>\nstream\n",
                        contentObjId, contentStream.length));
                out.write(contentStream);
                out.writeAscii("endstream\nendobj\n");

                offsets[pageObjId] = out.bytesWritten();
                out.writeAscii(String.format(Locale.US,
                        "%d 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.2f %.2f] /Resources << /XObject << /Im0 %d 0 R >> >> /Contents %d 0 R >>\nendobj\n",
                        pageObjId, p.pageW, p.pageH, imgObjId, contentObjId));

                if (listener != null) {
                    listener.onProgress(i + 1, pageCount);
                }
            }

            if (encryption != null) {
                offsets[encObjId] = out.bytesWritten();
                out.writeAscii(encObjId + " 0 obj\n" + encryption.buildEncryptDict() + "\nendobj\n");
            }

            long xrefStart = out.bytesWritten();
            out.writeAscii(String.format(Locale.US, "xref\n0 %d\n", totalObjs + 1));
            out.writeAscii("0000000000 65535 f \n");
            for (int objId = 1; objId <= totalObjs; objId++) {
                out.writeAscii(String.format(Locale.US, "%010d 00000 n \n", offsets[objId]));
            }
            if (encryption != null) {
                String idHex = encryption.getDocIdHex();
                out.writeAscii(String.format(Locale.US,
                        "trailer\n<< /Size %d /Root 1 0 R /Encrypt %d 0 R /ID [<%s> <%s>] >>\nstartxref\n%d\n%%%%EOF\n",
                        totalObjs + 1, encObjId, idHex, idHex, xrefStart));
            } else {
                out.writeAscii(String.format(Locale.US,
                        "trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n",
                        totalObjs + 1, xrefStart));
            }
            out.flush();
        }
    }

    private static final class CountingOutputStream extends OutputStream {
        private final OutputStream inner;
        private long count = 0;

        CountingOutputStream(OutputStream inner) {
            this.inner = inner;
        }

        long bytesWritten() {
            return count;
        }

        void writeAscii(String s) throws IOException {
            byte[] b = s.getBytes(StandardCharsets.US_ASCII);
            write(b, 0, b.length);
        }

        void writeBytes(String s) throws IOException {
            byte[] b = s.getBytes(StandardCharsets.ISO_8859_1);
            write(b, 0, b.length);
        }

        @Override
        public void write(int b) throws IOException {
            inner.write(b);
            count++;
        }

        @Override
        public void write(byte[] b, int off, int len) throws IOException {
            inner.write(b, off, len);
            count += len;
        }

        @Override
        public void flush() throws IOException {
            inner.flush();
        }

        @Override
        public void close() throws IOException {
            inner.close();
        }
    }
}
