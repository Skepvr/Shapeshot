# Shapeshot on your phone (Android)

The phone app is a remote control: you take a photo on your phone, your PC's
graphics card builds the 3D model, and you view and download it on the phone.
The AI is too heavy to run on a phone itself.

## 1. Get the APK (GitHub builds it for you)

1. Put this whole folder in a GitHub repo (for example `Skepvr/Shapeshot`).
   `.gitignore` already keeps out the AI models, your outputs and `config.json` (your phone key).
2. GitHub starts **Actions → Build Android APK** by itself (about 5 minutes).
   You can also start it by hand: Actions tab → Build Android APK → Run workflow.
3. On your phone, open `github.com/Skepvr/Shapeshot/releases`, tap **Shapeshot.apk**, then open it.
   Android asks you to allow installs from Chrome the first time; allow it, then install.
   Later builds install right over the old one.

## 2. Turn on phone access on the PC

Double-click **`start-with-phone.bat`** (instead of start.bat). If Windows Firewall
asks, allow Python on **Private networks**. Then click **Phone** in Shapeshot to see the
pairing QR code.

## 3. Pair

Open Shapeshot on the phone, tap **Scan QR code** and point it at the PC screen. That's it.
(No app? Scanning the code with the normal camera opens the same thing in Chrome.)

## Using it anywhere (not just home Wi-Fi)

1. Install **Tailscale** (free, tailscale.com) on the PC and on the phone.
2. Sign both in with the same account and turn it on.
3. Reopen the **Phone** panel on the PC: scan the code labelled **Tailscale - works anywhere**.

Tailscale makes a private, encrypted tunnel between your own devices, so nothing is
opened to the internet. **Don't port-forward Shapeshot on your router.**
If the phone can't connect over Tailscale, check Windows Firewall lets Python
through for the network Tailscale uses.

## Security, in short

- Phone access is **off** unless you use `start-with-phone.bat`.
- Every phone needs the pairing key (about 100 bits, random). It's saved as an HttpOnly cookie.
- 10 wrong keys from one address = locked out for 10 minutes.
- **Reset key** in the Phone panel instantly unpairs every phone.
- Phones can't use PC-only actions (open folders, see or reset the key).
- On home Wi-Fi the connection is plain HTTP (your Wi-Fi password protects it);
  over Tailscale everything is encrypted.

### Optional: sign the APK with your own private key
The repo includes a shared signing key so builds just work. To use your own:
```
keytool -genkeypair -keystore my.keystore -alias shapeshot -keyalg RSA -keysize 2048 -validity 10000
```
Then add these repo secrets (Settings → Secrets and variables → Actions):
`SIGNING_KEYSTORE_BASE64` (the file, base64-encoded), `SIGNING_KEYSTORE_PASSWORD`,
`SIGNING_KEY_ALIAS`, `SIGNING_KEY_PASSWORD`. Uninstall the old app once after switching keys.

## Files
```
android/                      the Android app (Kotlin, one screen + WebView)
  app/src/main/java/.../MainActivity.kt   pairing, camera, downloads
  app/src/main/assets/setup.html          the pairing screen
.github/workflows/android.yml  builds the APK and publishes a Release
web/mobile.html                the phone screen (served by your PC at /m)
phone.py                       pairing key, cookie check, lockout
start-with-phone.bat           runs Shapeshot with phone access on
```
