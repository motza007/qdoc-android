package com.qtensor.ocr;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Context;
import android.content.SharedPreferences;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Typeface;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.Window;
import android.view.WindowManager;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import com.android.billingclient.api.AcknowledgePurchaseParams;
import com.android.billingclient.api.BillingClient;
import com.android.billingclient.api.BillingClientStateListener;
import com.android.billingclient.api.BillingFlowParams;
import com.android.billingclient.api.BillingResult;
import com.android.billingclient.api.PendingPurchasesParams;
import com.android.billingclient.api.ProductDetails;
import com.android.billingclient.api.Purchase;
import com.android.billingclient.api.PurchasesUpdatedListener;
import com.android.billingclient.api.QueryProductDetailsParams;
import com.android.billingclient.api.QueryProductDetailsResult;
import com.android.billingclient.api.QueryPurchasesParams;

import java.lang.ref.WeakReference;
import java.util.Collections;
import java.util.List;

/**
 * Manages Pro entitlement state (Lifetime unlock ฿99 launch promo) via Google Play Billing v7.
 * Trial limits: max 1 saved ID card, max 1 saved signature, Share locked, and Pro feature gates.
 */
public final class ProEntitlementManager {

    private static final String TAG = "QDocBilling";
    public static final String SKU_PRO_UNLOCK = "qtensor_ocr_pro_lifetime";
    public static final String PRICE_DISPLAY = "฿99";
    public static final String REGULAR_PRICE_DISPLAY = "฿199";
    public static final int TRIAL_MAX_SAVED_CARDS = 1;
    public static final int TRIAL_MAX_SAVED_SIGS = 1;

    private static final String PREFS = "qtensor_pro_prefs";
    private static final String KEY_IS_PRO = "is_pro_lifetime";
    private static final String KEY_UNLOCK_TS = "unlock_ts_ms";
    private static final Handler MAIN_HANDLER = new Handler(Looper.getMainLooper());

    private static BillingClient sharedClient;
    private static WeakReference<Activity> pendingActivityRef;
    private static Runnable pendingUnlockCallback;

    private final Context ctx;

    public ProEntitlementManager(Context ctx) {
        this.ctx = ctx.getApplicationContext();
    }

    public boolean isPro() {
        return isPro(ctx);
    }

    public static boolean isPro(Context ctx) {
        if (ctx == null) return false;
        SharedPreferences sp = ctx.getApplicationContext().getSharedPreferences(PREFS, Context.MODE_PRIVATE);
        return sp.getBoolean(KEY_IS_PRO, false);
    }

    public void unlockProLocal() {
        grantProLocal(ctx);
    }

    private static void grantProLocal(Context ctx) {
        if (ctx == null) return;
        ctx.getApplicationContext().getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .edit()
                .putBoolean(KEY_IS_PRO, true)
                .putLong(KEY_UNLOCK_TS, System.currentTimeMillis())
                .apply();
    }

    public void resetProLocal() {
        ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .edit()
                .putBoolean(KEY_IS_PRO, false)
                .apply();
    }

    private static synchronized BillingClient getOrCreateClient(Context context) {
        Context appCtx = context.getApplicationContext();
        if (sharedClient == null) {
            sharedClient = BillingClient.newBuilder(appCtx)
                    .setListener((result, purchases) -> {
                        int code = result.getResponseCode();
                        Activity act = pendingActivityRef != null ? pendingActivityRef.get() : null;
                        if (code == BillingClient.BillingResponseCode.OK && purchases != null) {
                            boolean granted = false;
                            for (Purchase p : purchases) {
                                if (handleValidPurchase(appCtx, p)) {
                                    granted = true;
                                }
                            }
                            if (granted) {
                                if (act != null && !act.isFinishing()) {
                                    MAIN_HANDLER.post(() -> Toast.makeText(act, "ปลดล็อก QDoc Pro ถาวรสำเร็จ ✓", Toast.LENGTH_SHORT).show());
                                }
                                if (pendingUnlockCallback != null) {
                                    Runnable cb = pendingUnlockCallback;
                                    pendingUnlockCallback = null;
                                    MAIN_HANDLER.post(cb);
                                }
                            }
                        } else if (code == BillingClient.BillingResponseCode.ITEM_ALREADY_OWNED) {
                            syncPurchasesSilently(appCtx, () -> {
                                if (act != null && !act.isFinishing()) {
                                    Toast.makeText(act, "พบสิทธิ์ QDoc Pro เดิมและกู้คืนให้แล้ว ✓", Toast.LENGTH_SHORT).show();
                                }
                                if (pendingUnlockCallback != null) {
                                    Runnable cb = pendingUnlockCallback;
                                    pendingUnlockCallback = null;
                                    cb.run();
                                }
                            });
                        } else if (code == BillingClient.BillingResponseCode.USER_CANCELED) {
                            if (act != null && !act.isFinishing()) {
                                MAIN_HANDLER.post(() -> Toast.makeText(act, "ยกเลิกการชำระเงิน", Toast.LENGTH_SHORT).show());
                            }
                        } else {
                            Log.w(TAG, "Billing error code=" + code + " debug=" + result.getDebugMessage());
                            if (act != null && !act.isFinishing()) {
                                MAIN_HANDLER.post(() -> Toast.makeText(act, "ไม่สามารถดำเนินการ Google Play ได้ (รหัส " + code + ")", Toast.LENGTH_SHORT).show());
                            }
                        }
                    })
                    .enablePendingPurchases(PendingPurchasesParams.newBuilder().enableOneTimeProducts().build())
                    .build();
        }
        return sharedClient;
    }

    private static boolean handleValidPurchase(Context appCtx, Purchase purchase) {
        if (purchase == null || appCtx == null) return false;
        if (!purchase.getProducts().contains(SKU_PRO_UNLOCK)) return false;
        if (purchase.getPurchaseState() != Purchase.PurchaseState.PURCHASED) return false;
        grantProLocal(appCtx);
        if (!purchase.isAcknowledged() && sharedClient != null && sharedClient.isReady()) {
            AcknowledgePurchaseParams ack = AcknowledgePurchaseParams.newBuilder()
                    .setPurchaseToken(purchase.getPurchaseToken())
                    .build();
            sharedClient.acknowledgePurchase(ack, res ->
                    Log.i(TAG, "acknowledgePurchase rc=" + res.getResponseCode()));
        }
        return true;
    }

    private static void withReadyClient(Context context, Runnable onReady, Runnable onFailed) {
        BillingClient client = getOrCreateClient(context);
        if (client.isReady()) {
            onReady.run();
            return;
        }
        client.startConnection(new BillingClientStateListener() {
            @Override
            public void onBillingSetupFinished(BillingResult billingResult) {
                if (billingResult.getResponseCode() == BillingClient.BillingResponseCode.OK) {
                    MAIN_HANDLER.post(onReady);
                } else {
                    Log.w(TAG, "Billing setup failed rc=" + billingResult.getResponseCode()
                            + " msg=" + billingResult.getDebugMessage());
                    if (onFailed != null) MAIN_HANDLER.post(onFailed);
                }
            }

            @Override
            public void onBillingServiceDisconnected() {
                Log.w(TAG, "Billing service disconnected");
            }
        });
    }

    /** Starts real Google Play Billing purchase flow for lifetime Pro unlock. */
    public static void launchPurchase(Activity act, Runnable onUnlocked) {
        if (act == null || act.isFinishing()) return;
        final Context appCtx = act.getApplicationContext();
        pendingActivityRef = new WeakReference<>(act);
        pendingUnlockCallback = onUnlocked;

        withReadyClient(appCtx, () -> {
            BillingClient client = getOrCreateClient(appCtx);
            QueryProductDetailsParams.Product prod = QueryProductDetailsParams.Product.newBuilder()
                    .setProductId(SKU_PRO_UNLOCK)
                    .setProductType(BillingClient.ProductType.INAPP)
                    .build();
            QueryProductDetailsParams qParams = QueryProductDetailsParams.newBuilder()
                    .setProductList(Collections.singletonList(prod))
                    .build();
            client.queryProductDetailsAsync(qParams, (billingResult, queryResult) -> {
                List<ProductDetails> productDetailsList =
                        (queryResult != null) ? queryResult.getProductDetailsList() : null;
                if (billingResult.getResponseCode() != BillingClient.BillingResponseCode.OK
                        || productDetailsList == null || productDetailsList.isEmpty()) {
                    Log.w(TAG, "queryProductDetailsAsync empty/error rc=" + billingResult.getResponseCode());
                    MAIN_HANDLER.post(() -> {
                        if (!act.isFinishing()) {
                            Toast.makeText(act,
                                    "ยังไม่พบรายการสินค้าบน Google Play Store กรุณาตรวจสอบอินเทอร์เน็ตแล้วลองใหม่",
                                    Toast.LENGTH_LONG).show();
                        }
                    });
                    return;
                }
                ProductDetails pd = productDetailsList.get(0);
                BillingFlowParams.ProductDetailsParams pdp = BillingFlowParams.ProductDetailsParams.newBuilder()
                        .setProductDetails(pd)
                        .build();
                BillingFlowParams flowParams = BillingFlowParams.newBuilder()
                        .setProductDetailsParamsList(Collections.singletonList(pdp))
                        .build();
                MAIN_HANDLER.post(() -> {
                    if (!act.isFinishing()) {
                        BillingResult launchRes = client.launchBillingFlow(act, flowParams);
                        if (launchRes.getResponseCode() != BillingClient.BillingResponseCode.OK) {
                            Toast.makeText(act, "ไม่สามารถเปิดหน้าชำระเงิน Google Play ได้", Toast.LENGTH_SHORT).show();
                        }
                    }
                });
            });
        }, () -> {
            if (!act.isFinishing()) {
                Toast.makeText(act, "ไม่สามารถเชื่อมต่อ Google Play Billing ได้ กรุณาตรวจสอบ Play Store", Toast.LENGTH_LONG).show();
            }
        });
    }

    /** Restores existing Google Play lifetime Pro purchases. */
    public static void restorePurchases(Activity act, Runnable onRestored, Runnable onNotFound) {
        if (act == null || act.isFinishing()) return;
        final Context appCtx = act.getApplicationContext();
        withReadyClient(appCtx, () -> {
            BillingClient client = getOrCreateClient(appCtx);
            QueryPurchasesParams qp = QueryPurchasesParams.newBuilder()
                    .setProductType(BillingClient.ProductType.INAPP)
                    .build();
            client.queryPurchasesAsync(qp, (billingResult, purchases) -> {
                boolean found = false;
                if (billingResult.getResponseCode() == BillingClient.BillingResponseCode.OK && purchases != null) {
                    for (Purchase p : purchases) {
                        if (handleValidPurchase(appCtx, p)) {
                            found = true;
                        }
                    }
                }
                final boolean restored = found;
                MAIN_HANDLER.post(() -> {
                    if (restored) {
                        if (!act.isFinishing()) {
                            Toast.makeText(act, "กู้คืนสิทธิ์ QDoc Pro เรียบร้อยแล้ว ✓", Toast.LENGTH_SHORT).show();
                        }
                        if (onRestored != null) onRestored.run();
                    } else {
                        if (onNotFound != null) {
                            onNotFound.run();
                        } else if (!act.isFinishing()) {
                            Toast.makeText(act, "ยังไม่พบประวัติการซื้อ QDoc Pro ในบัญชี Google นี้", Toast.LENGTH_SHORT).show();
                        }
                    }
                });
            });
        }, () -> {
            if (!act.isFinishing()) {
                Toast.makeText(act, "ไม่สามารถเชื่อมต่อ Google Play เพื่อตรวจสอบสิทธิ์ได้", Toast.LENGTH_SHORT).show();
            }
        });
    }

    /** Silently syncs owned Google Play purchases in background when online. */
    public static void syncPurchasesSilently(Context context, Runnable onUnlocked) {
        if (context == null) return;
        final Context appCtx = context.getApplicationContext();
        withReadyClient(appCtx, () -> {
            BillingClient client = getOrCreateClient(appCtx);
            QueryPurchasesParams qp = QueryPurchasesParams.newBuilder()
                    .setProductType(BillingClient.ProductType.INAPP)
                    .build();
            client.queryPurchasesAsync(qp, (billingResult, purchases) -> {
                if (billingResult.getResponseCode() == BillingClient.BillingResponseCode.OK && purchases != null) {
                    boolean found = false;
                    for (Purchase p : purchases) {
                        if (handleValidPurchase(appCtx, p)) found = true;
                    }
                    if (found && onUnlocked != null) {
                        MAIN_HANDLER.post(onUnlocked);
                    }
                }
            });
        }, null);
    }

    /** Blocks Share actions when in Trial mode and prompts the user with a bottom Pro upgrade sheet. */
    public static boolean requireProForShare(Activity act) {
        if (act == null) return false;
        if (isPro(act)) return true;
        showProUpgradeBottomSheet(act, "โหมดทดลองใช้ไม่สามารถแชร์ไฟล์ได้ อัปเกรดเป็น Pro เพื่อปลดล็อกการแชร์ทุกฟังก์ชัน", null);
        return false;
    }

    public static void showProUpgradeBottomSheet(Activity act, String reason, Runnable onUnlocked) {
        if (act == null || act.isFinishing()) return;
        int dp8 = LiquidGlass.dp(act, 8);
        int dp12 = LiquidGlass.dp(act, 12);
        int dp16 = LiquidGlass.dp(act, 16);

        LinearLayout body = new LinearLayout(act);
        body.setOrientation(LinearLayout.VERTICAL);
        body.setBackground(LiquidGlass.surface(act, 20, true, 0xFFD97706, false));
        body.setPadding(dp16, dp16, dp16, dp16);

        LinearLayout topRow = new LinearLayout(act);
        topRow.setOrientation(LinearLayout.HORIZONTAL);
        topRow.setGravity(Gravity.CENTER_VERTICAL);

        FrameLayout crownWell = LiquidGlass.iconWell(act, R.drawable.ic_crown, 40, 20, 0xFFD97706, true);
        LinearLayout.LayoutParams cwLp = new LinearLayout.LayoutParams(
                LiquidGlass.dp(act, 40), LiquidGlass.dp(act, 40));
        cwLp.rightMargin = LiquidGlass.dp(act, 10);
        crownWell.setLayoutParams(cwLp);
        topRow.addView(crownWell);

        LinearLayout titleCol = new LinearLayout(act);
        titleCol.setOrientation(LinearLayout.VERTICAL);
        titleCol.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        TextView titleTv = new TextView(act);
        titleTv.setText("ปลดล็อก QDoc Pro (" + PRICE_DISPLAY + " · โปรเปิดตัว)");
        titleTv.setTextColor(0xFF0F172A);
        titleTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 15.5f);
        titleTv.setTypeface(Typeface.DEFAULT_BOLD);
        titleCol.addView(titleTv);

        LinearLayout priceRow = new LinearLayout(act);
        priceRow.setOrientation(LinearLayout.HORIZONTAL);
        priceRow.setGravity(Gravity.CENTER_VERTICAL);

        TextView regPriceTv = new TextView(act);
        regPriceTv.setText("ปกติ " + REGULAR_PRICE_DISPLAY);
        regPriceTv.setTextColor(0xFF94A3B8);
        regPriceTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
        regPriceTv.setPaintFlags(regPriceTv.getPaintFlags() | Paint.STRIKE_THRU_TEXT_FLAG);
        LinearLayout.LayoutParams rpLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        rpLp.rightMargin = LiquidGlass.dp(act, 6);
        regPriceTv.setLayoutParams(rpLp);
        priceRow.addView(regPriceTv);

        TextView promoPriceTv = new TextView(act);
        promoPriceTv.setText("เหลือ " + PRICE_DISPLAY + " ตลอดชีพ");
        promoPriceTv.setTextColor(0xFF059669);
        promoPriceTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
        promoPriceTv.setTypeface(Typeface.DEFAULT_BOLD);
        priceRow.addView(promoPriceTv);
        titleCol.addView(priceRow);

        TextView reasonTv = new TextView(act);
        reasonTv.setText(reason != null ? reason : "ปลดล็อกฟีเจอร์ระดับ Pro ถาวร");
        reasonTv.setTextColor(0xFF475569);
        reasonTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
        titleCol.addView(reasonTv);
        topRow.addView(titleCol);
        body.addView(topRow);

        TextView perkTv = new TextView(act);
        perkTv.setText("แชร์ไฟล์ได้ทุกฟังก์ชัน · บันทึก Word/Excel และ PDF หลายหน้า · AI เบลอข้อมูล PDPA · ตั้งรหัสผ่าน PDF 128-bit · เก็บบัตรและลายเซ็นไม่จำกัด");
        perkTv.setTextColor(0xFF334155);
        perkTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
        perkTv.setBackground(LiquidGlass.solidPill(act, 12, 0xFFFEF3C7));
        perkTv.setPadding(dp12, LiquidGlass.dp(act, 10), dp12, LiquidGlass.dp(act, 10));
        LinearLayout.LayoutParams pLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        pLp.topMargin = dp12;
        pLp.bottomMargin = dp12;
        perkTv.setLayoutParams(pLp);
        body.addView(perkTv);

        final AlertDialog[] dlgRef = new AlertDialog[1];
        LinearLayout unlockBtn = LiquidGlass.vectorActionPill(
                act, R.drawable.ic_crown, "ปลดล็อก Pro ถาวร " + PRICE_DISPLAY + " (ปกติ " + REGULAR_PRICE_DISPLAY + ")",
                0xFF10B981, Color.WHITE, v -> launchPurchase(act, () -> {
                    if (dlgRef[0] != null) dlgRef[0].dismiss();
                    if (onUnlocked != null) onUnlocked.run();
                }));
        unlockBtn.setLayoutParams(new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LiquidGlass.dp(act, 44)));
        body.addView(unlockBtn);

        TextView laterTv = new TextView(act);
        laterTv.setText("ไว้ทีหลัง (ใช้งานโหมดทดลองใช้ต่อ)");
        laterTv.setTextColor(0xFF64748B);
        laterTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
        laterTv.setTypeface(Typeface.DEFAULT_BOLD);
        laterTv.setGravity(Gravity.CENTER);
        laterTv.setPadding(0, LiquidGlass.dp(act, 10), 0, LiquidGlass.dp(act, 2));
        laterTv.setOnClickListener(v -> {
            if (dlgRef[0] != null) dlgRef[0].dismiss();
        });
        body.addView(laterTv);

        FrameLayout wrap = new FrameLayout(act);
        wrap.setPadding(dp12, dp8, dp12, LiquidGlass.dp(act, 14));
        wrap.addView(body);

        AlertDialog dlg = new AlertDialog.Builder(act).setView(wrap).create();
        dlgRef[0] = dlg;
        dlg.show();
        if (dlg.getWindow() != null) {
            Window win = dlg.getWindow();
            win.setBackgroundDrawableResource(android.R.color.transparent);
            win.setGravity(Gravity.BOTTOM);
            win.setLayout(WindowManager.LayoutParams.MATCH_PARENT, WindowManager.LayoutParams.WRAP_CONTENT);
        }
    }
}
