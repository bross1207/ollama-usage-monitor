#!/bin/bash
# Builds Ollama Dash.app, a normal macOS application you can keep in
# /Applications, the Dock or on the Desktop.
#
#   bash scripts/bundle-macos.sh             build the app into target/release/bundle/
#   bash scripts/bundle-macos.sh --install   also copy it into /Applications
#   bash scripts/bundle-macos.sh --release   also sign it with your Developer ID, pack it
#                                            into a disk image and have Apple notarize it,
#                                            so anyone can download and open it
#
# The first two need only the Rust toolchain and the tools that ship with macOS.
#
# --release is for the person publishing the app. It needs a Developer ID
# certificate and a saved notarization sign-in, and it hands the work to a
# separate signing script (sign-app.sh; its README covers the one-time setup).
# Three environment variables adjust it; none is needed in the usual case:
#
#   SIGN_APP         path to sign-app.sh      (default: ~/dev/app_signing/sign-app.sh)
#   SIGN_IDENTITY    which identity to use    (default: the Developer ID in your keychain)
#   NOTARY_PROFILE   notarytool profile name  (default: notary)
set -euo pipefail

APP_NAME="Ollama Dash"
BIN_NAME="ollama-dash"
BUNDLE_ID="dev.local.ollama-dash"

if [[ "$(uname)" != "Darwin" ]]; then
  echo "This script builds a macOS app and must be run on a Mac." >&2
  exit 1
fi

INSTALL=0
RELEASE=0
for arg in "$@"; do
  case "$arg" in
    --install) INSTALL=1 ;;
    --release) RELEASE=1 ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed -e '$d' -e 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown option: $arg (use --install, --release or --help)" >&2; exit 1 ;;
  esac
done

SIGN_APP="${SIGN_APP:-$HOME/dev/app_signing/sign-app.sh}"
if [[ "$RELEASE" == 1 && ! -f "$SIGN_APP" ]]; then
  echo "--release needs the signing script, which was not found at:" >&2
  echo "  $SIGN_APP" >&2
  echo "Set SIGN_APP to where sign-app.sh is. Without --release this script builds an app for this Mac only." >&2
  exit 1
fi

cd "$(dirname "$0")/.."
VERSION="$(sed -n 's/^version *= *"\(.*\)"/\1/p' Cargo.toml | head -n 1)"

echo "Building $BIN_NAME $VERSION (release)..."
cargo build --release

APP="target/release/bundle/$APP_NAME.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "target/release/$BIN_NAME" "$APP/Contents/MacOS/$BIN_NAME"
cp assets/icon.icns "$APP/Contents/Resources/AppIcon.icns"

cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>                 <string>$APP_NAME</string>
  <key>CFBundleDisplayName</key>          <string>$APP_NAME</string>
  <key>CFBundleIdentifier</key>           <string>$BUNDLE_ID</string>
  <key>CFBundleExecutable</key>           <string>$BIN_NAME</string>
  <key>CFBundleIconFile</key>             <string>AppIcon</string>
  <key>CFBundlePackageType</key>          <string>APPL</string>
  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
  <key>CFBundleShortVersionString</key>   <string>$VERSION</string>
  <key>CFBundleVersion</key>              <string>$VERSION</string>
  <key>LSMinimumSystemVersion</key>       <string>11.0</string>
  <key>LSApplicationCategoryType</key>    <string>public.app-category.developer-tools</string>
  <key>NSHighResolutionCapable</key>      <true/>
  <key>NSPrincipalClass</key>             <string>NSApplication</string>
</dict>
</plist>
PLIST

# Sign for this Mac only ("ad hoc"), so macOS treats the bundle as intact.
if ! codesign --force --sign - "$APP" >/dev/null 2>&1; then
  echo "Note: could not sign the app; it should still open on this Mac."
fi

echo "Built $APP"

if [[ "$RELEASE" == 1 ]]; then
  # Sign with the Developer ID, build the disk image, notarize and staple.
  DMG_NAME="${APP_NAME// /-}-$VERSION"
  sign_args=(--app "$APP" --notary-profile "${NOTARY_PROFILE:-notary}" --dmg-name "$DMG_NAME")
  if [[ -n "${SIGN_IDENTITY:-}" ]]; then
    sign_args+=(--identity "$SIGN_IDENTITY")
  fi
  bash "$SIGN_APP" "${sign_args[@]}"
  DMG="target/release/bundle/$DMG_NAME.dmg"
  echo
  echo "Release image: $DMG"
  echo "To publish it on GitHub, from a pushed commit:"
  echo "  gh release create v$VERSION \"$DMG\" --title \"$APP_NAME $VERSION\" --notes \"...\""
fi

if [[ "$INSTALL" == 1 ]]; then
  DEST="/Applications/$APP_NAME.app"
  rm -rf "$DEST"
  cp -R "$APP" "$DEST"
  echo "Installed $DEST"
  echo "Open it from Launchpad or Spotlight, or drag it to the Dock."
elif [[ "$RELEASE" == 0 ]]; then
  echo "Open it with:  open \"$APP\""
  echo "Or run this script again with --install to copy it into /Applications."
fi
