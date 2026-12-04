package com.qtensor.ocr;

import android.Manifest;
import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.ImageFormat;
import android.graphics.Paint;
import android.graphics.Rect;
import android.graphics.SurfaceTexture;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;
import android.hardware.camera2.TotalCaptureResult;
import android.hardware.camera2.params.MeteringRectangle;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.Image;
import android.media.ImageReader;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.util.Size;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.Surface;
import android.view.TextureView;
import android.view.View;
import android.view.ViewGroup;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.io.FileOutputStream;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Built-in Camera2 document scanner preserving full sensor sharpness,
 * tap-to-focus, AF lock before capture, and high-quality edge/NR settings.
 */
public final class DocumentCameraActivity extends Activity {

    public static final String EXTRA_OUTPUT_PATH = "extra_output_path";

    private TextureView textureView;
    private GuideOverlayView guideOverlay;
    private TextView infoPill;
    private TextView torchBtn;
    private View shutterBtn;

    private HandlerThread bgThread;
    private Handler bgHandler;

    private String cameraId;
    private int sensorOrientation = 90;
    private Rect activeArraySize;
    private int maxAfRegions = 0;
    private int maxAeRegions = 0;
    private boolean hasFlash = false;
    private boolean supportsContinuousAf = false;
    private boolean supportsHighEdge = false;
    private boolean supportsHighNr = false;

    private Size previewSize;
    private Size captureSize;
    private CameraDevice cameraDevice;
    private CameraCaptureSession captureSession;
    private ImageReader imageReader;
    private CaptureRequest.Builder previewBuilder;

    private boolean torchOn = false;
    private String outputPath;
    private final AtomicBoolean capturing = new AtomicBoolean(false);
    private final AtomicBoolean stillDispatched = new AtomicBoolean(false);
    private volatile int lastAfState = CaptureResult.CONTROL_AF_STATE_INACTIVE;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        outputPath = getIntent().getStringExtra(EXTRA_OUTPUT_PATH);
        if (outputPath == null || outputPath.isEmpty()) {
            outputPath = new File(getCacheDir(), "camera_capture_raw.jpg").getAbsolutePath();
        }
        buildUi();
    }

    private float dpF(float v) {
        return TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, getResources().getDisplayMetrics());
    }

    private int dp(float v) {
        return Math.round(dpF(v));
    }

    private void buildUi() {
        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(Color.BLACK);

        FrameLayout previewHost = new FrameLayout(this);
        previewHost.setBackgroundColor(Color.BLACK);
        textureView = new TextureView(this);
        FrameLayout.LayoutParams tvLp = new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT, Gravity.CENTER);
        previewHost.addView(textureView, tvLp);
        root.addView(previewHost, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        guideOverlay = new GuideOverlayView(this);
        root.addView(guideOverlay, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        textureView.setOnTouchListener((v, ev) -> {
            if (ev.getAction() == MotionEvent.ACTION_DOWN) {
                triggerTapFocus(ev.getX(), ev.getY(), v.getWidth(), v.getHeight());
            }
            return true;
        });

        // Top controls bar
        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.HORIZONTAL);
        topBar.setGravity(Gravity.CENTER_VERTICAL);
        topBar.setPadding(dp(16), dp(14), dp(16), dp(14));
        topBar.setBackgroundColor(0x66000000);

        TextView closeBtn = makeTopChip("✕", v -> {
            setResult(RESULT_CANCELED);
            finish();
        });
        topBar.addView(closeBtn);

        infoPill = new TextView(this);
        infoPill.setText("Camera2 · HD Document");
        infoPill.setTextColor(Color.WHITE);
        infoPill.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
        infoPill.setTypeface(Typeface.DEFAULT_BOLD);
        infoPill.setGravity(Gravity.CENTER);
        infoPill.setPadding(dp(12), dp(6), dp(12), dp(6));
        GradientDrawable pillBg = new GradientDrawable();
        pillBg.setColor(0x881E293B);
        pillBg.setCornerRadius(dpF(18));
        infoPill.setBackground(pillBg);
        LinearLayout.LayoutParams pillLp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        pillLp.setMargins(dp(12), 0, dp(12), 0);
        topBar.addView(infoPill, pillLp);

        torchBtn = makeTopChip("⚡ ปิด", v -> toggleTorch());
        topBar.addView(torchBtn);

        root.addView(topBar, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP));

        // Bottom controls bar
        LinearLayout bottomBar = new LinearLayout(this);
        bottomBar.setOrientation(LinearLayout.VERTICAL);
        bottomBar.setGravity(Gravity.CENTER_HORIZONTAL);
        bottomBar.setPadding(dp(16), dp(14), dp(16), dp(22));
        bottomBar.setBackgroundColor(0x88000000);

        TextView hint = new TextView(this);
        hint.setText("แตะหน้าจอเพื่อโฟกัส · วางเอกสารให้ตรงกรอบ");
        hint.setTextColor(0xFFE2E8F0);
        hint.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
        hint.setGravity(Gravity.CENTER);
        LinearLayout.LayoutParams hLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        hLp.bottomMargin = dp(12);
        bottomBar.addView(hint, hLp);

        FrameLayout shutterRing = new FrameLayout(this);
        GradientDrawable outerRing = new GradientDrawable();
        outerRing.setShape(GradientDrawable.OVAL);
        outerRing.setColor(Color.TRANSPARENT);
        outerRing.setStroke(dp(3.5f), Color.WHITE);
        shutterRing.setBackground(outerRing);
        int ringSz = dp(76);

        shutterBtn = new View(this);
        GradientDrawable innerDot = new GradientDrawable();
        innerDot.setShape(GradientDrawable.OVAL);
        innerDot.setColor(Color.WHITE);
        shutterBtn.setBackground(innerDot);
        FrameLayout.LayoutParams dotLp = new FrameLayout.LayoutParams(dp(60), dp(60), Gravity.CENTER);
        shutterRing.addView(shutterBtn, dotLp);
        shutterRing.setOnClickListener(v -> onShutterClicked());

        bottomBar.addView(shutterRing, new LinearLayout.LayoutParams(ringSz, ringSz));
        root.addView(bottomBar, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM));

        setContentView(root);
    }

    private TextView makeTopChip(String label, View.OnClickListener listener) {
        TextView tv = new TextView(this);
        tv.setText(label);
        tv.setTextColor(Color.WHITE);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13.5f);
        tv.setTypeface(Typeface.DEFAULT_BOLD);
        tv.setPadding(dp(14), dp(8), dp(14), dp(8));
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(0x881E293B);
        bg.setCornerRadius(dpF(18));
        tv.setBackground(bg);
        tv.setOnClickListener(listener);
        return tv;
    }

    @Override
    protected void onResume() {
        super.onResume();
        startBgThread();
        capturing.set(false);
        stillDispatched.set(false);
        if (textureView.isAvailable()) {
            openCamera(textureView.getWidth(), textureView.getHeight());
        } else {
            textureView.setSurfaceTextureListener(new TextureView.SurfaceTextureListener() {
                @Override
                public void onSurfaceTextureAvailable(SurfaceTexture st, int w, int h) {
                    openCamera(w, h);
                }
                @Override
                public void onSurfaceTextureSizeChanged(SurfaceTexture st, int w, int h) {
                    updateTextureAspect();
                }
                @Override
                public boolean onSurfaceTextureDestroyed(SurfaceTexture st) {
                    return true;
                }
                @Override
                public void onSurfaceTextureUpdated(SurfaceTexture st) {}
            });
        }
    }

    @Override
    protected void onPause() {
        closeCamera();
        stopBgThread();
        super.onPause();
    }

    private void startBgThread() {
        if (bgThread != null) return;
        bgThread = new HandlerThread("Camera2DocBg");
        bgThread.start();
        bgHandler = new Handler(bgThread.getLooper());
    }

    private void stopBgThread() {
        if (bgThread == null) return;
        bgThread.quitSafely();
        try {
            bgThread.join(1000);
        } catch (InterruptedException ignored) {}
        bgThread = null;
        bgHandler = null;
    }

    private static boolean containsInt(int[] arr, int target) {
        if (arr == null) return false;
        for (int v : arr) {
            if (v == target) return true;
        }
        return false;
    }

    private void selectCameraAndSizes(CameraManager mgr) throws CameraAccessException {
        String chosen = null;
        for (String id : mgr.getCameraIdList()) {
            CameraCharacteristics ch = mgr.getCameraCharacteristics(id);
            Integer facing = ch.get(CameraCharacteristics.LENS_FACING);
            if (facing != null && facing == CameraCharacteristics.LENS_FACING_BACK) {
                chosen = id;
                break;
            }
        }
        if (chosen == null && mgr.getCameraIdList().length > 0) {
            chosen = mgr.getCameraIdList()[0];
        }
        if (chosen == null) throw new CameraAccessException(CameraAccessException.CAMERA_ERROR, "No camera");

        cameraId = chosen;
        CameraCharacteristics ch = mgr.getCameraCharacteristics(cameraId);
        Integer ori = ch.get(CameraCharacteristics.SENSOR_ORIENTATION);
        sensorOrientation = (ori != null) ? ori : 90;
        activeArraySize = ch.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE);
        Integer afReg = ch.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AF);
        Integer aeReg = ch.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AE);
        maxAfRegions = (afReg != null) ? afReg : 0;
        maxAeRegions = (aeReg != null) ? aeReg : 0;
        Boolean fl = ch.get(CameraCharacteristics.FLASH_INFO_AVAILABLE);
        hasFlash = (fl != null && fl);

        supportsContinuousAf = containsInt(
                ch.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES),
                CameraCharacteristics.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
        supportsHighEdge = containsInt(
                ch.get(CameraCharacteristics.EDGE_AVAILABLE_EDGE_MODES),
                CameraCharacteristics.EDGE_MODE_HIGH_QUALITY);
        supportsHighNr = containsInt(
                ch.get(CameraCharacteristics.NOISE_REDUCTION_AVAILABLE_NOISE_REDUCTION_MODES),
                CameraCharacteristics.NOISE_REDUCTION_MODE_HIGH_QUALITY);

        StreamConfigurationMap map = ch.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
        Size[] jpegs = (map != null) ? map.getOutputSizes(ImageFormat.JPEG) : null;
        Size[] prevs = (map != null) ? map.getOutputSizes(SurfaceTexture.class) : null;

        captureSize = pickBestCaptureSize(jpegs);
        previewSize = pickBestPreviewSize(prevs, captureSize);
    }

    private static Size pickBestCaptureSize(Size[] sizes) {
        if (sizes == null || sizes.length == 0) return new Size(3072, 2304);
        Size bestIdeal = null;
        long bestIdealArea = 0;
        Size largest = sizes[0];
        long largestArea = 0;
        for (Size s : sizes) {
            int maxSide = Math.max(s.getWidth(), s.getHeight());
            long area = (long) s.getWidth() * s.getHeight();
            if (area > largestArea) {
                largestArea = area;
                largest = s;
            }
            if (maxSide >= 2000 && maxSide <= 4200 && area > bestIdealArea) {
                bestIdealArea = area;
                bestIdeal = s;
            }
        }
        return (bestIdeal != null) ? bestIdeal : largest;
    }

    private static Size pickBestPreviewSize(Size[] sizes, Size cap) {
        if (sizes == null || sizes.length == 0) return new Size(1440, 1080);
        double targetRatio = (cap != null && cap.getHeight() > 0)
                ? ((double) cap.getWidth() / cap.getHeight()) : (4.0 / 3.0);
        Size bestMatch = null;
        long bestMatchArea = 0;
        Size fallback = sizes[0];
        long fallbackArea = 0;
        for (Size s : sizes) {
            int maxSide = Math.max(s.getWidth(), s.getHeight());
            if (maxSide > 1920) continue;
            long area = (long) s.getWidth() * s.getHeight();
            if (area > fallbackArea) {
                fallbackArea = area;
                fallback = s;
            }
            double ratio = (double) s.getWidth() / Math.max(1, s.getHeight());
            if (Math.abs(ratio - targetRatio) < 0.08 && area > bestMatchArea) {
                bestMatchArea = area;
                bestMatch = s;
            }
        }
        return (bestMatch != null) ? bestMatch : fallback;
    }

    private void openCamera(int viewW, int viewH) {
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            Toast.makeText(this, "ไม่มีสิทธิ์เข้าถึงกล้อง", Toast.LENGTH_SHORT).show();
            finish();
            return;
        }
        try {
            CameraManager mgr = (CameraManager) getSystemService(Context.CAMERA_SERVICE);
            selectCameraAndSizes(mgr);
            runOnUiThread(() -> {
                updateTextureAspect();
                if (!hasFlash && torchBtn != null) torchBtn.setVisibility(View.GONE);
                if (infoPill != null && captureSize != null) {
                    infoPill.setText(captureSize.getWidth() + "×" + captureSize.getHeight() + " · AF");
                }
            });

            imageReader = ImageReader.newInstance(
                    captureSize.getWidth(), captureSize.getHeight(), ImageFormat.JPEG, 2);
            imageReader.setOnImageAvailableListener(reader -> {
                Image img = reader.acquireLatestImage();
                if (img == null) return;
                try {
                    ByteBuffer buf = img.getPlanes()[0].getBuffer();
                    byte[] bytes = new byte[buf.remaining()];
                    buf.get(bytes);
                    try (FileOutputStream fos = new FileOutputStream(outputPath)) {
                        fos.write(bytes);
                    }
                    runOnUiThread(() -> {
                        Intent res = new Intent();
                        res.putExtra(EXTRA_OUTPUT_PATH, outputPath);
                        setResult(RESULT_OK, res);
                        finish();
                    });
                } catch (Exception e) {
                    capturing.set(false);
                    runOnUiThread(() -> Toast.makeText(
                            DocumentCameraActivity.this, "บันทึกภาพไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show());
                } finally {
                    img.close();
                }
            }, bgHandler);

            mgr.openCamera(cameraId, new CameraDevice.StateCallback() {
                @Override
                public void onOpened(CameraDevice camera) {
                    cameraDevice = camera;
                    createPreviewSession();
                }
                @Override
                public void onDisconnected(CameraDevice camera) {
                    camera.close();
                    cameraDevice = null;
                }
                @Override
                public void onError(CameraDevice camera, int error) {
                    camera.close();
                    cameraDevice = null;
                    runOnUiThread(() -> {
                        Toast.makeText(DocumentCameraActivity.this, "เปิดกล้องไม่สำเร็จ (" + error + ")", Toast.LENGTH_SHORT).show();
                        finish();
                    });
                }
            }, bgHandler);
        } catch (Exception e) {
            Toast.makeText(this, "เริ่มกล้องไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_LONG).show();
            finish();
        }
    }

    private void updateTextureAspect() {
        if (textureView == null || previewSize == null) return;
        View parent = (View) textureView.getParent();
        if (parent == null || parent.getWidth() <= 0 || parent.getHeight() <= 0) return;

        int pw = parent.getWidth();
        int ph = parent.getHeight();
        boolean swapped = (sensorOrientation == 90 || sensorOrientation == 270);
        int dispW = swapped ? previewSize.getHeight() : previewSize.getWidth();
        int dispH = swapped ? previewSize.getWidth() : previewSize.getHeight();

        float scale = Math.min((float) pw / Math.max(1, dispW), (float) ph / Math.max(1, dispH));
        int tw = Math.round(dispW * scale);
        int th = Math.round(dispH * scale);
        FrameLayout.LayoutParams lp = (FrameLayout.LayoutParams) textureView.getLayoutParams();
        if (lp.width != tw || lp.height != th) {
            lp.width = tw;
            lp.height = th;
            lp.gravity = Gravity.CENTER;
            textureView.setLayoutParams(lp);
        }
    }

    private void createPreviewSession() {
        if (cameraDevice == null || !textureView.isAvailable()) return;
        try {
            SurfaceTexture st = textureView.getSurfaceTexture();
            st.setDefaultBufferSize(previewSize.getWidth(), previewSize.getHeight());
            Surface prevSurface = new Surface(st);

            previewBuilder = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
            previewBuilder.addTarget(prevSurface);
            applyPreviewDefaults(previewBuilder);

            cameraDevice.createCaptureSession(
                    Arrays.asList(prevSurface, imageReader.getSurface()),
                    new CameraCaptureSession.StateCallback() {
                        @Override
                        public void onConfigured(CameraCaptureSession session) {
                            if (cameraDevice == null) return;
                            captureSession = session;
                            updatePreviewRepeating();
                        }
                        @Override
                        public void onConfigureFailed(CameraCaptureSession session) {
                            runOnUiThread(() -> Toast.makeText(
                                    DocumentCameraActivity.this, "ตั้งค่ากล้องไม่สำเร็จ", Toast.LENGTH_SHORT).show());
                        }
                    }, bgHandler);
        } catch (Exception e) {
            runOnUiThread(() -> Toast.makeText(
                    DocumentCameraActivity.this, "สร้าง Preview ไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_SHORT).show());
        }
    }

    private void applyPreviewDefaults(CaptureRequest.Builder b) {
        if (supportsContinuousAf) {
            b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
        }
        b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON);
        b.set(CaptureRequest.CONTROL_AE_ANTIBANDING_MODE, CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_AUTO);
        b.set(CaptureRequest.FLASH_MODE, (hasFlash && torchOn) ? CaptureRequest.FLASH_MODE_TORCH : CaptureRequest.FLASH_MODE_OFF);
    }

    private void updatePreviewRepeating() {
        if (captureSession == null || previewBuilder == null) return;
        try {
            captureSession.setRepeatingRequest(previewBuilder.build(), previewCallback, bgHandler);
        } catch (Exception ignored) {}
    }

    private final CameraCaptureSession.CaptureCallback previewCallback = new CameraCaptureSession.CaptureCallback() {
        @Override
        public void onCaptureProgressed(CameraCaptureSession session, CaptureRequest request, CaptureResult partial) {
            handleAfResult(partial);
        }
        @Override
        public void onCaptureCompleted(CameraCaptureSession session, CaptureRequest request, TotalCaptureResult result) {
            handleAfResult(result);
        }
    };

    private void handleAfResult(CaptureResult r) {
        Integer af = r.get(CaptureResult.CONTROL_AF_STATE);
        if (af != null) lastAfState = af;
        if (capturing.get() && !stillDispatched.get()) {
            if (af == null ||
                af == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED ||
                af == CaptureResult.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED ||
                af == CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED) {
                if (stillDispatched.compareAndSet(false, true)) {
                    captureStillNow();
                }
            }
        }
    }

    private void toggleTorch() {
        if (!hasFlash) return;
        torchOn = !torchOn;
        if (torchBtn != null) torchBtn.setText(torchOn ? "⚡ เปิด" : "⚡ ปิด");
        if (previewBuilder != null) {
            previewBuilder.set(CaptureRequest.FLASH_MODE,
                    torchOn ? CaptureRequest.FLASH_MODE_TORCH : CaptureRequest.FLASH_MODE_OFF);
            updatePreviewRepeating();
        }
    }

    private void triggerTapFocus(float tx, float ty, int vw, int vh) {
        if (captureSession == null || previewBuilder == null || activeArraySize == null || vw <= 0 || vh <= 0) return;
        int[] tvLoc = new int[2];
        int[] ovLoc = new int[2];
        textureView.getLocationInWindow(tvLoc);
        guideOverlay.getLocationInWindow(ovLoc);
        guideOverlay.showFocusPoint(tx + (tvLoc[0] - ovLoc[0]), ty + (tvLoc[1] - ovLoc[1]));

        float nx = Math.max(0f, Math.min(1f, tx / vw));
        float ny = Math.max(0f, Math.min(1f, ty / vh));
        float sx, sy;
        if (sensorOrientation == 90) {
            sx = ny; sy = 1f - nx;
        } else if (sensorOrientation == 270) {
            sx = 1f - ny; sy = nx;
        } else if (sensorOrientation == 180) {
            sx = 1f - nx; sy = 1f - ny;
        } else {
            sx = nx; sy = ny;
        }
        int aw = activeArraySize.width();
        int ah = activeArraySize.height();
        int half = Math.max(60, Math.min(aw, ah) / 10);
        int cx = activeArraySize.left + Math.round(sx * aw);
        int cy = activeArraySize.top + Math.round(sy * ah);
        Rect r = new Rect(
                Math.max(activeArraySize.left, cx - half),
                Math.max(activeArraySize.top, cy - half),
                Math.min(activeArraySize.right, cx + half),
                Math.min(activeArraySize.bottom, cy + half));
        if (r.width() <= 0 || r.height() <= 0) return;
        MeteringRectangle[] rects = new MeteringRectangle[]{new MeteringRectangle(r, MeteringRectangle.METERING_WEIGHT_MAX)};

        try {
            if (maxAfRegions > 0) previewBuilder.set(CaptureRequest.CONTROL_AF_REGIONS, rects);
            if (maxAeRegions > 0) previewBuilder.set(CaptureRequest.CONTROL_AE_REGIONS, rects);
            previewBuilder.set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_CANCEL);
            captureSession.capture(previewBuilder.build(), null, bgHandler);

            previewBuilder.set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_START);
            captureSession.capture(previewBuilder.build(), previewCallback, bgHandler);

            previewBuilder.set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_IDLE);
            updatePreviewRepeating();
        } catch (Exception ignored) {}
    }

    private void onShutterClicked() {
        if (!capturing.compareAndSet(false, true)) return;
        stillDispatched.set(false);
        if (shutterBtn != null) shutterBtn.setAlpha(0.5f);

        if (!supportsContinuousAf || captureSession == null || previewBuilder == null ||
            lastAfState == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED ||
            lastAfState == CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED) {
            if (stillDispatched.compareAndSet(false, true)) {
                captureStillNow();
            }
            return;
        }

        try {
            previewBuilder.set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_START);
            captureSession.capture(previewBuilder.build(), previewCallback, bgHandler);
        } catch (Exception e) {
            if (stillDispatched.compareAndSet(false, true)) captureStillNow();
            return;
        }

        if (bgHandler != null) {
            bgHandler.postDelayed(() -> {
                if (capturing.get() && stillDispatched.compareAndSet(false, true)) {
                    captureStillNow();
                }
            }, 650);
        }
    }

    private void captureStillNow() {
        if (cameraDevice == null || captureSession == null) {
            capturing.set(false);
            return;
        }
        try {
            CaptureRequest.Builder still = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE);
            still.addTarget(imageReader.getSurface());
            if (supportsContinuousAf) {
                still.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
            }
            still.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON);
            still.set(CaptureRequest.CONTROL_AE_ANTIBANDING_MODE, CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_AUTO);
            still.set(CaptureRequest.JPEG_QUALITY, (byte) 96);
            if (supportsHighEdge) still.set(CaptureRequest.EDGE_MODE, CaptureRequest.EDGE_MODE_HIGH_QUALITY);
            if (supportsHighNr) still.set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_HIGH_QUALITY);
            still.set(CaptureRequest.FLASH_MODE, (hasFlash && torchOn) ? CaptureRequest.FLASH_MODE_TORCH : CaptureRequest.FLASH_MODE_OFF);

            int rot = getWindowManager().getDefaultDisplay().getRotation();
            int devDeg = (rot == Surface.ROTATION_90) ? 90 : (rot == Surface.ROTATION_180 ? 180 : (rot == Surface.ROTATION_270 ? 270 : 0));
            int jpegOri = (sensorOrientation - devDeg + 360) % 360;
            still.set(CaptureRequest.JPEG_ORIENTATION, jpegOri);

            captureSession.stopRepeating();
            captureSession.capture(still.build(), new CameraCaptureSession.CaptureCallback() {}, bgHandler);
        } catch (Exception e) {
            capturing.set(false);
            runOnUiThread(() -> {
                if (shutterBtn != null) shutterBtn.setAlpha(1f);
                Toast.makeText(DocumentCameraActivity.this, "ถ่ายภาพไม่สำเร็จ: " + e.getMessage(), Toast.LENGTH_SHORT).show();
            });
        }
    }

    private void closeCamera() {
        try {
            if (captureSession != null) {
                captureSession.close();
                captureSession = null;
            }
        } catch (Exception ignored) {}
        try {
            if (cameraDevice != null) {
                cameraDevice.close();
                cameraDevice = null;
            }
        } catch (Exception ignored) {}
        try {
            if (imageReader != null) {
                imageReader.close();
                imageReader = null;
            }
        } catch (Exception ignored) {}
    }

    private static final class GuideOverlayView extends View {
        private final Paint bracketPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint gridPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint focusPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private float focusX = -1f, focusY = -1f;
        private long focusUntilMs = 0L;
        private final float d;

        GuideOverlayView(Context ctx) {
            super(ctx);
            d = ctx.getResources().getDisplayMetrics().density;
            bracketPaint.setColor(0xCC10B981);
            bracketPaint.setStyle(Paint.Style.STROKE);
            bracketPaint.setStrokeWidth(2.6f * d);
            bracketPaint.setStrokeCap(Paint.Cap.ROUND);

            gridPaint.setColor(0x33FFFFFF);
            gridPaint.setStyle(Paint.Style.STROKE);
            gridPaint.setStrokeWidth(1f * d);

            focusPaint.setColor(0xFF10B981);
            focusPaint.setStyle(Paint.Style.STROKE);
            focusPaint.setStrokeWidth(2.2f * d);
        }

        void showFocusPoint(float x, float y) {
            focusX = x;
            focusY = y;
            focusUntilMs = System.currentTimeMillis() + 1100L;
            invalidate();
            postDelayed(this::invalidate, 1150L);
        }

        @Override
        protected void onDraw(Canvas canvas) {
            super.onDraw(canvas);
            int w = getWidth(), h = getHeight();
            if (w <= 0 || h <= 0) return;

            float l = w * 0.08f, r = w * 0.92f;
            float t = h * 0.12f, b = h * 0.80f;
            float arm = 24f * d;

            // Faint 3x3 alignment grid inside guide frame
            float gw = (r - l) / 3f, gh = (b - t) / 3f;
            canvas.drawLine(l + gw, t, l + gw, b, gridPaint);
            canvas.drawLine(l + 2f * gw, t, l + 2f * gw, b, gridPaint);
            canvas.drawLine(l, t + gh, r, t + gh, gridPaint);
            canvas.drawLine(l, t + 2f * gh, r, t + 2f * gh, gridPaint);

            // Corner brackets
            canvas.drawLine(l, t + arm, l, t, bracketPaint);
            canvas.drawLine(l, t, l + arm, t, bracketPaint);
            canvas.drawLine(r - arm, t, r, t, bracketPaint);
            canvas.drawLine(r, t, r, t + arm, bracketPaint);
            canvas.drawLine(l, b - arm, l, b, bracketPaint);
            canvas.drawLine(l, b, l + arm, b, bracketPaint);
            canvas.drawLine(r - arm, b, r, b, bracketPaint);
            canvas.drawLine(r, b, r, b - arm, bracketPaint);

            if (focusX >= 0f && System.currentTimeMillis() < focusUntilMs) {
                float rad = 28f * d;
                canvas.drawCircle(focusX, focusY, rad, focusPaint);
            }
        }
    }
}
