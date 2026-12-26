# Light Bender

**Clean caustics in Blender's Cycles. Free and open source.**

![Light Bender](images/splash.jpg)

Light Bender is a version of Blender 5.3.1 that adds photon caustics to Cycles: the light patterns that glass, water and metal throw on the things around them. You tick one checkbox and render as usual.

**[Download](https://github.com/SliWillY/light-bender/releases)** · **[User guide](https://github.com/SliWillY/light-bender/blob/light-bender-0.9-beta/doc/light_bender/user_guide.md)** · **[Report a bug](https://github.com/SliWillY/light-bender/issues/new?template=bug_report.yml)** · **[Sponsor](https://github.com/sponsors/SliWillY)**

## Made with Light Bender

<p align="center">
<a href="images/show_perfume_amber.jpg"><img src="images/show_perfume_amber.jpg" width="48.1%" alt="A square perfume bottle with amber glass light on the table"></a>
<a href="images/show_perfume_rose.jpg"><img src="images/show_perfume_rose.jpg" width="48.1%" alt="A lying perfume bottle with rose light behind it"></a>
<a href="images/show_crystal_shell.jpg"><img src="images/show_crystal_shell.jpg" width="48.1%" alt="A crystal shell throwing rainbows"></a>
<a href="images/show_crystal_vase.jpg"><img src="images/show_crystal_vase.jpg" width="48.1%" alt="A twisted crystal vase with rainbows"></a>
<a href="images/show_gold_bangle.jpg"><img src="images/show_gold_bangle.jpg" width="48.1%" alt="A twisted gold bangle with a star of light around it"></a>
<a href="images/show_gold_egg.jpg"><img src="images/show_gold_egg.jpg" width="48.1%" alt="A pierced gold egg with its reflected light"></a>
<a href="images/show_juice_tall.jpg"><img src="images/show_juice_tall.jpg" width="48.1%" alt="A tall glass of juice in a sunbeam"></a>
<a href="images/show_juice_low.jpg"><img src="images/show_juice_low.jpg" width="48.1%" alt="A cut glass of pink juice in a sunbeam"></a>
<a href="images/show_pool.jpg"><img src="images/show_pool.jpg" width="96.7%" alt="A pool with a swim ring in the sun"></a>
</p>

*Each took 10 to 41 minutes on one RTX 4070 Ti, denoising included. Click a picture to see it larger.*

## Same scene, same render time

![A glass of water in low sun, in Blender and in Light Bender](images/glass_compare.jpg)

*A glass of water in low sun, 27 seconds.*

![A pool, in Blender and in Light Bender](images/pool_compare.jpg)

*A pool, 31 seconds.*

RTX 4070 Ti, 1920 × 1080, denoised with OpenImageDenoise, then cropped and scaled down. The times are Light Bender's, at 300 samples. Blender ran with its default Light Paths settings and got a little longer: 30 and 38 seconds.

## What it does

- **Glass, water and metal** throw caustics, including caustics you see through glass.
- **Rainbows** from glass with dispersion.
- **Light beams in fog and smoke**, with a separate checkbox.
- **Your scenes work as they are:** normal Cycles materials and lights, motion blur, the denoisers and the viewport.
- **Switched off, it renders like normal Blender.**

## What you need

- Windows 10 or 11, 64-bit.
- One NVIDIA RTX card (20 series or newer) with driver 590 or newer, set to **OptiX**, or just your CPU.
- With an AMD or Intel graphics card, photon caustics run on the CPU only. There is no Mac or Linux version yet.

## Try it

1. [Download the ZIP](https://github.com/SliWillY/light-bender/releases) and extract it to its own folder. It sits next to your normal Blender and keeps its own settings.
2. Start `blender.exe`. If Windows shows a warning, click **More info**, then **Run anyway**. It appears because the program isn't signed.
3. In **Render Properties**, tick **Photon Caustics (Light Bender)** and render. The first render on a graphics card waits up to 42 seconds while it prepares.

Is the scene lit by a sky or an HDRI? Then also tick **Cast** in **World Properties > Settings > Surface**. The [user guide](https://github.com/SliWillY/light-bender/blob/light-bender-0.9-beta/doc/light_bender/user_guide.md) shows every setting on one page.

## Good to know

- **It's a beta.** Keep normal Blender for paid work until you trust it on your scenes.
- **Your files stay normal `.blend` files.** They open and render in official Blender 5.3, without the photon caustics.
- **It costs some render time.** Simple glass scenes take about 15% longer than normal Cycles at default settings. Rooms with a lot of glass and sharp metal caustics take about 45% to 75% longer.
- **A few coloured specks can stay**, mostly from sunlight that bounces off a floor before it goes through glass. More samples help.
- **Fast movement needs more samples.** In motion blur, a surface that rises or sinks quickly can show its caustics too dark at low sample counts.

The user guide lists what doesn't work yet.

## How it works

Cycles traces paths from the camera, and those paths rarely find a small lamp through curved glass. Light Bender also works from the other side. On every sample it traces about a million photons from the lights, through the glass, and stores where they land. The camera's paths then collect the photons near the point they see. The collecting radius shrinks with every sample, so the picture gets sharper as it renders.

The photons use Cycles' own materials, and Cycles skips the light that the photons bring, so nothing is counted twice. The results were checked against long renders from Cycles, [Mitsuba 3](https://www.mitsuba-renderer.org/) and [pbrt-v4](https://pbrt.org/).

The code is mostly in `intern/cycles/integrator/photon_*` and `intern/cycles/kernel/integrator/photon_*`.

## Build it yourself

The steps and the exact tool versions are in [`release/lightbender/README.md`](https://github.com/SliWillY/light-bender/blob/light-bender-0.9-beta/release/lightbender/README.md).

## Helping

Light Bender is free for everyone. If you'd like to support it, you can [sponsor it](https://github.com/sponsors/SliWillY).

Bug reports help most: use **Help > Report a Bug** in the program, which fills in your version and graphics card. This is a one-person project and doesn't take code contributions, but you're free to build and share your own version ([details](https://github.com/SliWillY/light-bender/blob/light-bender-0.9-beta/.github/CONTRIBUTING.md)).

## Licence

Light Bender as a whole is under the GNU General Public License, version 3, like Blender. Single files may have a different, compatible licence: the photon code in Cycles is under Apache 2.0. Your renders are yours.

Light Bender is based on [Blender](https://www.blender.org) and wouldn't exist without it. It is an independent project and isn't made or supported by the Blender Foundation, so please don't report its problems to Blender.
