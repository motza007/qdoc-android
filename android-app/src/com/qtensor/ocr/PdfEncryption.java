package com.qtensor.ocr;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.SecureRandom;
import java.util.Arrays;

/**
 * Standard PDF 1.4 RC4-128 Encryption Engine (V=2, R=3, Length=128, P=-4 / 0xFFFFFFFC).
 * Encrypts binary streams and strings compatible with Android PdfRenderer, Chrome, Adobe, and iOS Preview.
 */
public final class PdfEncryption {

    private static final byte[] PADDING = new byte[]{
            (byte) 0x28, (byte) 0xBF, (byte) 0x4E, (byte) 0x5E,
            (byte) 0x4E, (byte) 0x75, (byte) 0x8A, (byte) 0x41,
            (byte) 0x64, (byte) 0x00, (byte) 0x4E, (byte) 0x56,
            (byte) 0xFF, (byte) 0xFA, (byte) 0x01, (byte) 0x08,
            (byte) 0x2E, (byte) 0x2E, (byte) 0x00, (byte) 0xB6,
            (byte) 0xD0, (byte) 0x68, (byte) 0x3E, (byte) 0x80,
            (byte) 0x2F, (byte) 0x0C, (byte) 0xA9, (byte) 0xFE,
            (byte) 0x64, (byte) 0x53, (byte) 0x69, (byte) 0x7A
    };

    private static final int PERMISSIONS = -4; // Print/Copy/Extract allowed; open requires user password

    private final byte[] docId = new byte[16];
    private final byte[] oValue;
    private final byte[] uValue;
    private final byte[] encKey;

    public PdfEncryption(String userPassword, String ownerPassword) {
        new SecureRandom().nextBytes(docId);
        byte[] uPad = padPassword(userPassword);
        byte[] oPad = padPassword((ownerPassword != null && !ownerPassword.isEmpty()) ? ownerPassword : userPassword);
        this.oValue = computeOwnerValue(oPad, uPad);
        this.encKey = computeEncryptionKey(uPad, oValue, docId);
        this.uValue = computeUserValue(encKey, docId);
    }

    public byte[] encryptObjectBytes(int objNum, byte[] data) {
        if (data == null) return new byte[0];
        try {
            MessageDigest md5 = MessageDigest.getInstance("MD5");
            md5.update(encKey);
            md5.update(new byte[]{
                    (byte) (objNum & 0xFF),
                    (byte) ((objNum >> 8) & 0xFF),
                    (byte) ((objNum >> 16) & 0xFF),
                    0, 0 // genNum = 0
            });
            byte[] objKey = md5.digest(); // 16 bytes (n=16 => n+5 truncated to min(16, 21)=16)
            return rc4(objKey, data);
        } catch (Exception e) {
            throw new IllegalStateException("PDF encryption failed", e);
        }
    }

    public String getDocIdHex() {
        return toHex(docId);
    }

    public String buildEncryptDict() {
        return "<< /Filter /Standard /V 2 /R 3 /Length 128 /P " + PERMISSIONS
                + " /O <" + toHex(oValue) + "> /U <" + toHex(uValue) + "> >>";
    }

    private static byte[] padPassword(String pwd) {
        byte[] raw = (pwd != null) ? pwd.getBytes(StandardCharsets.ISO_8859_1) : new byte[0];
        byte[] out = new byte[32];
        int copyLen = Math.min(32, raw.length);
        System.arraycopy(raw, 0, out, 0, copyLen);
        if (copyLen < 32) {
            System.arraycopy(PADDING, 0, out, copyLen, 32 - copyLen);
        }
        return out;
    }

    private static byte[] computeOwnerValue(byte[] oPad, byte[] uPad) {
        try {
            MessageDigest md5 = MessageDigest.getInstance("MD5");
            byte[] key = md5.digest(oPad);
            for (int i = 0; i < 50; i++) {
                md5.reset();
                key = md5.digest(key);
            }
            byte[] val = rc4(key, uPad);
            byte[] xorKey = new byte[16];
            for (int i = 1; i <= 19; i++) {
                for (int j = 0; j < 16; j++) xorKey[j] = (byte) (key[j] ^ i);
                val = rc4(xorKey, val);
            }
            return val;
        } catch (Exception e) {
            throw new IllegalStateException("computeOwnerValue failed", e);
        }
    }

    private static byte[] computeEncryptionKey(byte[] uPad, byte[] oVal, byte[] id) {
        try {
            MessageDigest md5 = MessageDigest.getInstance("MD5");
            md5.update(uPad);
            md5.update(oVal);
            md5.update(new byte[]{
                    (byte) (PERMISSIONS & 0xFF),
                    (byte) ((PERMISSIONS >> 8) & 0xFF),
                    (byte) ((PERMISSIONS >> 16) & 0xFF),
                    (byte) ((PERMISSIONS >> 24) & 0xFF)
            });
            md5.update(id);
            byte[] key = md5.digest();
            for (int i = 0; i < 50; i++) {
                md5.reset();
                key = md5.digest(key);
            }
            return Arrays.copyOf(key, 16);
        } catch (Exception e) {
            throw new IllegalStateException("computeEncryptionKey failed", e);
        }
    }

    private static byte[] computeUserValue(byte[] encKey, byte[] id) {
        try {
            MessageDigest md5 = MessageDigest.getInstance("MD5");
            md5.update(PADDING);
            md5.update(id);
            byte[] digest = md5.digest();
            byte[] val = rc4(encKey, digest);
            byte[] xorKey = new byte[16];
            for (int i = 1; i <= 19; i++) {
                for (int j = 0; j < 16; j++) xorKey[j] = (byte) (encKey[j] ^ i);
                val = rc4(xorKey, val);
            }
            byte[] out = new byte[32];
            System.arraycopy(val, 0, out, 0, 16);
            new SecureRandom().nextBytes(Arrays.copyOfRange(out, 16, 32));
            return out;
        } catch (Exception e) {
            throw new IllegalStateException("computeUserValue failed", e);
        }
    }

    private static byte[] rc4(byte[] key, byte[] data) {
        byte[] s = new byte[256];
        for (int i = 0; i < 256; i++) s[i] = (byte) i;
        int j = 0;
        for (int i = 0; i < 256; i++) {
            j = (j + (s[i] & 0xFF) + (key[i % key.length] & 0xFF)) & 0xFF;
            byte tmp = s[i];
            s[i] = s[j];
            s[j] = tmp;
        }
        byte[] out = new byte[data.length];
        int i = 0;
        j = 0;
        for (int k = 0; k < data.length; k++) {
            i = (i + 1) & 0xFF;
            j = (j + (s[i] & 0xFF)) & 0xFF;
            byte tmp = s[i];
            s[i] = s[j];
            s[j] = tmp;
            int t = ((s[i] & 0xFF) + (s[j] & 0xFF)) & 0xFF;
            out[k] = (byte) (data[k] ^ s[t]);
        }
        return out;
    }

    private static String toHex(byte[] bytes) {
        char[] hex = "0123456789ABCDEF".toCharArray();
        char[] out = new char[bytes.length * 2];
        for (int i = 0; i < bytes.length; i++) {
            int v = bytes[i] & 0xFF;
            out[i * 2] = hex[v >>> 4];
            out[i * 2 + 1] = hex[v & 0x0F];
        }
        return new String(out);
    }
}
