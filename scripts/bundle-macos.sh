#!/bin/bash
# Builds Ollama Dash.app, a normal macOS application you can keep in
# /Applications, the Dock or on the Desktop.
#
#   bash scripts/bundle-macos.sh             build the app into target/release/bundle/
#   bash scripts/bundle-macos.sh --install   also copy it into /Applications
#
# Needs only the Rust toolchain and the tools that ship with macOS.
set -euo pipefail

APP_NAME="Ollama Dash"
BIN_NAME="ollama-dash"
BUNDLE_ID="dev.local.ollama-dash"

if [[ "$(uname)" != "Darwin" ]]; then
  echo "This script builds a macOS app and must be run on a Mac." >&2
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

if [[ "${1:-}" == "--install" ]]; then
  DEST="/Applications/$APP_NAME.app"
  rm -rf "$DEST"
  cp -R "$APP" "$DEST"
  echo "Installed $DEST"
  echo "Open it from Launchpad or Spotlight, or drag it to the Dock."
else
  echo "Open it with:  open \"$APP\""
  echo "Or run this script again with --install to copy it into /Applications."
fi
