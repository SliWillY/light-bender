# Light Bender logo sources and outputs

From the checkout root, preview with Python 3.10+ and Pillow, using a 1024 × 1024 RGBA PNG.
A square, self-contained SVG also works with CairoSVG and Cairo available.

```
python release/lightbender/make_logo_files.py icon_1024.png --one-colour one_colour_white_1024.png --root path/to/preview
```

Omit `--root` to replace the artwork in the checkout. Start with hydrated LFS files.
Inspect the preview first, especially at 16 px and in both high contrast modes.
Rebuild the binaries after replacing the sources. Keep the resource names and icon IDs stable.

The 0.9 Beta artwork uses a separate white silhouette on transparency for the menu,
file glyphs, symbolic icon and high contrast tiles. Both inputs have the same size and
visibility checks. The Windows generator writes 153 files. Without `--one-colour` it uses
the main mark for monochrome icons too. The silhouette uses a 50% alpha threshold.
On a completely opaque tile luminance and the top left corner determine the background.
The SVGs use filled paths sampled on a 512 grid with up to 32 colors, since the
application SVG reader cannot load an embedded bitmap. Fine detail and gradients may change.
The symbol replaces the whole old wordmark. It does not add lettering.

## Windows

* `release/windows/icons/winblender.ico` and `winblenderfile.ico` contain 32-bit RGBA
  frames at 16, 24, 32, 48, 64, 96, 128 and 256 px. The second puts the mark on a folded
  sheet. `winblender.rc:12–13` embeds APPICON and BLENDERFILE for the executable and launcher.
  Windows draws the title, taskbar, Alt-Tab, shortcuts and Explorer from these resources.
  Registration is separate. NSIS and WiX also reference the application ICO.
* `release/windows/msix/Assets/`, its `contrast-black/` and `contrast-white/` subfolders
  each hold 45 PNGs. The existing file names and pixel dimensions are the manifest.
  `AppxManifest.xml.template` selects the Store, tile and taskbar families. Center the mark
  on the canvas, white on black or black on white in the contrast sets.
  The five scale suffixes are 100, 125, 150, 200 and 400.

| PNG stem | Sizes in pixels, square unless stated |
| --- | --- |
| Square44x44Logo | 44, 55, 66, 88, 176 |
| Square71x71Logo | 71, 89, 107, 142, 284 |
| Square150x150Logo | 150, 188, 225, 300, 600 |
| Square310x310Logo | 310, 388, 465, 620, 1240 |
| StoreLogo | 50, 63, 75, 100, 200 |
| Wide310x150Logo | 310×150, 388×188, 465×225, 620×300, 1240×600 |
| Square44x44Logo targetsize | 16, 24, 32, 48, 256 in normal, unplated and lightunplated. The 24 px unplated suffix follows targetsize. |

* `release/windows/installer_wix/WIX_UI_BANNER.bmp` (493×58) and `WIX_UI_DIALOG.png`
  (493×312) keep the background outside the old wordmark panel. See
  `build_files/cmake/packaging.cmake:88–115`. Installer and Store assets are outside the ZIP.

## Interface and splash

This version uses individual SVGs in `release/datafiles/icons_svg/`. There is no single
bitmap sheet to repaint. `source/blender/editors/datafiles/CMakeLists.txt:1032–1040`
embeds each as C data and dispatches by the ID from `editors/include/UI_icons.hh`.
The geometry files in `icons/` and `icons_blend/` are unrelated.

| File | Canvas and use |
| --- | --- |
| blender.svg | 1800×1500, centered mono. Top left menu (`space_topbar.py:115`), client title bar (`wm_window_csd_draw.cc:179`), BlendData, filters and file browser. |
| file_blend.svg | 1600², solid page outline and mark. File browser, recent files, filters, asset and pose actions (`filelist.cc:342,389,1952`, `interface_template_recent_files.cc:203`, `rna_space.cc:4530,8065`, `space_filebrowser.py`, `pose_library/gui.py`). |
| file_backup.svg | 1600², dashed page and mark. Backup files (`filelist.cc:392,1954`). |
| blender_logo_large.svg | 5236.3638×1600, left aligned mono. Project Settings calls the overlay at `interface_template_project_splash.cc:84` and `wm_splash_screen.cc:143`. |

The startup splash loads the separate 1000×500 `release/datafiles/splash.png`
or project artwork without that overlay (`wm_splash_screen.cc:245`). The picture carries
the name. The program adds the version, stage and Blender base at the upper right.
About uses the product title and credits (`wm_splash_screen.cc:590`,
`scripts/startup/bl_operators/wm.py:3652`). It has no separate logo image.
The historical `release/datafiles/splash_template.xcf` has a 96² logo layer at (12, 4).
Only those four RGBA tiles are replaced. Its old version text and other layers stay intact.
This GIMP template is outside the build.

## Other targets

* `release/freedesktop/icons/scalable/apps/blender.svg` (128², color) supplies Linux
  desktops and Wayland's compiled application icon (`windowmanager/CMakeLists.txt:138`).
  `symbolic/apps/blender-symbolic.svg` (16²) is its black silhouette.
* Under `release/darwin/Blender.app/Contents/Resources/`, `blender_icon_legacy.icns` uses
  16, 32, 128 and 256 pt at 1× and 2×. `Blender_Legacy_Document_Icon.icns` adds 512 pt
  at both scales. Each frame is a PNG. See `Contents/Info.plist` for selection.
* `release/darwin/blender_liquid_glass.icon/Assets/Blender Logo.svg` (1024²) is the layer
  named in `icon.json`. The generated `Resources/Assets.car` requires Xcode on macOS.
  The script calls `xcrun actool` there and writes its partial plist at the output root.
  On other hosts only the source is generated. Rebuild the catalog on a Mac before shipping it.
* `release/darwin/background.tif` and `buildbot/background.tif` are 1080×700 disk image
  backgrounds. Cover the old wordmark with a dark panel and center the new mark.
* `doc/python_api/static/blender_logo.svg` (about 208×60) and `favicon.png` (192²)
  supply the API documentation header and tab.

## Text to review separately

The top bar fallback (`space_topbar.py:117`), Quit (`wm_operators.cc:2525–2527`),
factory preferences (`space_userpref.py:144`, `wm_files.cc:2939`), short command output and help
(`creator_args.cc`, `wm_init_exit.cc`),
Windows debug and factory startup messages, Store display fields, the Linux desktop name
and package metadata still identify the program as Blender. Review these when naming
the distribution. Preserve file format labels, .blend, attribution, donations, website
and manual links. The generator changes no UI text.
