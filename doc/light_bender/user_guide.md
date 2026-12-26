# Light Bender guide

![The same glass, Photon Caustics off and on](images/switch.jpg)

Tick **Photon Caustics** in **Render Properties** and render. The defaults suit most scenes. Two things to know first:

- **Sky or HDRI light makes no caustics until you turn it on** (number 19 below).
- **On the graphics card, tick just one RTX card under OptiX, without the CPU.** With both ticked, or two cards, you get normal Cycles. The CPU alone works too.

If something is missing, a note at the bottom of the panel tells you why.

## The panel

*Render Properties, below Light Paths.*

![The Photon Caustics panel with every setting numbered from 1 to 12](images/panel.jpg)

1. **Photon Caustics** turns it on. It finds glass, water and metal by itself.

2. **Photons (M)**: millions of photons per sample. More is cleaner and slower. Leave it at 1. Fine dots in dark areas? Try 4.

3. **Radius Mode**: **Auto** for stills. **Fixed** for animation: it sets the radius in metres, so try 0.001 m for a glass and 0.01 m for a pool.

4. **Radius**: small is sharp but grainy, big is smooth but soft. Leave it at 2.

    ![Radius 0.5, 2 and 8](images/radius.jpg)

5. **Radius per Pixel**: sharper but grainier caustics right in front of the camera. Only for a low camera over a long floor.

6. **Casters**: **All** uses every glass and metal object. **Selected** uses only the ones you mark (13 and 15).

7. **Intensity**: how bright the caustics are. 1 is realistic.

8. **Volume Caustics**: light beams in fog and smoke. Also set **Light Paths > Max Bounces > Volume** to 1 or more. It's slower.

    ![Volume Caustics off and on](images/volume.jpg)

9. **Guiding**: sends more photons where the camera looks. Leave it on.

10. **Denoise Direct Caustics**: turn it off for rainbows. The denoiser washes out the turquoise and the violet. Then render 300 samples or more, because the caustics keep their grain.

    ![Two white vases in a rainbow: with Denoise Direct Caustics on the big one is lime green, with it off it is turquoise](images/denoise_direct.jpg)

11. **Max Bounces**: how many times a photon can bounce. Leave both at 32.

12. **Glossy Threshold**: set it to 0.14 when light on a dark, polished floor looks too weak.

    ![Three coloured glass vases on black stone: at 0.20 the floor is dull, at 0.14 their light glows on it](images/glossy_threshold.jpg)

## Objects, materials, lights and the world

![The settings on objects, materials, lights, the world and the view layer, numbered from 13 to 20](images/elsewhere.jpg)

13. **Object Cast**: marks an object for **Casters: Selected**. With **All**, it sends more photons to that object, which helps a small glass in a big scene.

14. **Object Receive**: turn it off and no caustics land on this object.

15. **Material Cast**: like 13, for everything with this material.

16. **Material Emit**: turn it off and a glowing material still glows, but makes no caustics. Good for screens and backdrops.

17. **Light Cast**: turn it off and the light makes no caustics. Good for fill lights.

18. **Caustics Only**: the light makes caustics and nothing else. Use it to add caustics without changing your lighting. It needs 17 on.

19. **World Cast**: off by default. Turn it on when a sky or an HDRI lights the scene.

    ![A glass vase lit by the sky, World Cast off and on](images/world_cast.jpg)

20. **Caustics** pass: saves the caustics on their own for compositing.

## Tips

- **Samples:** 256 to 512 when the caustics are the main thing, with **Noise Threshold** off.
- **Denoiser:** use **OptiX** on an RTX card.
- **Rainbows:** use the **Principled BSDF** with **Dispersion Scale** 1 and an **Abbe Number** of 15 to 25. The Glass BSDF can't do them.
- **Coloured dots that won't go away:** turn **Cast** off on the light, copy the light, turn **Caustics Only** on for the copy and light-link it to the glass.
- **Animation:** keep the clock beside **Seed** off. Give frames with motion blur more samples.
- **Drinks:** leave a gap of 0.1 mm between the liquid and the glass. If they touch, the drink looks murky and its light goes dull.

    ![Pink juice that touches the glass, and juice that is 0.1 mm smaller](images/liquid_gap.jpg)

## What doesn't work yet

- AMD and Intel graphics cards, and more than one card at a time. Use the CPU instead.
- Open Shading Language on the graphics card. It works on the CPU.
- Fire, glowing smoke, glowing hair and glowing point clouds make no caustics.
- Rainbows seen through glass stay grainy. They need many samples.
- In motion blur, a surface that rises or sinks fast needs 200 samples or more, or its caustics are too dark.
- When graphics memory runs short, it uses fewer photons: same brightness, more grain.
