/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Caustic photon pass: trace one photon path from a light and store its photons.
 *
 * Area, point, spot and sun lights emit photons, each along what camera paths see of it, with its
 * own shader evaluated as camera paths evaluate it, at the distance they see the light from
 * (photon_emit_area_light(), photon_emit_point_light(), photon_emit_sun_light(),
 * photon_light_connect()); only the Light Path node's depth outputs in a light's shader read the
 * photon's bounce counts. Emissive triangles of mesh objects emit too (photon_emit_mesh_light()),
 * on both sides and whatever their material's Emission Sampling: a camera path gets a triangle's
 * light by a BSDF-sampled ray that hits it, if the ray's kind sees the object, and by light
 * sampling only from a side that Emission Sampling serves, weighted against the hit as stock does
 * (photon_closure_sums_light_eval()). So a side without multiple importance is the opposite of a
 * light with Multiple Importance off: hits only.
 *
 * The world emits photons too if its shader emits (photon_emit_world()): a distant emitter, like a
 * sun in every direction. A camera path gets its light by a BSDF-sampled ray that leaves the
 * scene, if the world is visible to the ray's type (World > Ray Visibility), and by light sampling
 * only if the world has a background light: with portals, or with Sampling on and a shader that
 * varies. So a plain colour, or any world with Sampling None and no portals, is the mesh side
 * without light sampling again: hits only, weight one. With a background light the hit is weighted
 * against light sampling as stock does it, with the light's pdf from the first scattering vertex,
 * portals included. The photon's light goes to the world's light group.
 *
 * If the scene has casters (surfaces whose material or object is ticked), most photons aim at
 * their bounding spheres (photon_emit_direction_aimed(), photon_sun_start_aimed()), weighted by
 * the density of the mixture: the expected result is unchanged, only where the photons go.
 * Photons come only from the ticked lights (Cast Photon Caustics), the world if ticked, and
 * emissive triangles whose material has Emit Photons on, and are stored only on objects that
 * receive, with Casters: All and Selected (decision D62): the light of an unticked emitter, and
 * the caustics on an object with Receive off, drop out, as with the caustics cut alone. With
 * Casters: Selected photons aim with the same share as with All (M3.6.T3 item 6, decision D94 B),
 * and only light that has left a caster surface by a glossy, transmission or transparent bounce
 * is stored: what a caster scatters diffusely makes no caustics in that mode. The unaimed share
 * carries the light that reaches a caster indirectly (off a wall, through fog or a ray portal).
 *
 * Photons use Cycles' own shading (shader_setup_from_ray, surface_shader_eval) and closure
 * sampling, so they see the same materials as camera paths, including dispersion: like a camera
 * path, a photon switches to one sampled wavelength the first time it meets dispersive glass.
 *
 * A photon carries two throughputs, through the closures that a camera path arriving by a diffuse
 * ray sees without the caustics cut (full) and with it (kept), and stores the difference: the
 * light that camera paths with the cut can no longer reach. The cut does more than drop closures:
 * under it Principled no longer attenuates its base by the specular layer and the coat, and smooth
 * thin glass disappears instead of becoming transparent, so the difference can be negative.
 *
 * Rough reflection lobes act as diffuse closures (M3.T8, D67): a reflection lobe of roughness T
 * or more (photon_lobe_is_rough(), T = 0.2, KernelIntegrator::photon_rough_threshold) is kept by
 * the cut, a camera path that bounces off it is cut at its next surface (PATH_RAY_PHOTON_CUT) and
 * goes on gathering, and photons are stored on it and gathered with it (photon_shader_gathers(),
 * photon_gather()); its share of a gather takes only the photon light that came straight from
 * what the cut removes at the previous vertex, the direct part (M3.IQF, throughput_cont).
 * Transmission lobes stay sharp at any roughness, so caustics through frosted glass stay photons.
 * On the light side nothing else
 * changes: the kept throughput already keeps a rough lobe (the cut does), so light that bounces
 * off one first is no caustic, and a camera path that leaves a vertex by a rough lobe goes on cut,
 * as after a diffuse one (photon_camera_side_glossy_share(), photon_cut_keeps_rough()). The class
 * is frozen when a shader's evaluation ends (MicrofacetBsdf::photon_rough), before Filter Glossy
 * raises alphas, so the cut, the camera's bounce and the gather classify each lobe alike.
 *
 * A photon samples its next direction from the full closures shaded from its own side. Cycles'
 * BSDFs are not reciprocal (Principled's layering albedos and coat tint, the multi-GGX energy
 * scale, Fresnel and Layer Weight nodes, backfacing), so the weights come from the camera's side:
 * the vertex is shaded again as a camera path arriving from the sampled direction wo sees it, and
 * its closures are evaluated toward the photon's incoming direction wi, without and with the cut.
 * Each closure's value includes the cosine to its own normal at wi, so the camera path's
 * measurement over the photon's pdf is f * |wo.Ng| / (|wi.Ng| pdf) (the shading-normal adjoint,
 * Veach 1997, eq. 5.19), with no eta^2 at refraction: the camera's own BSDF values are used. That
 * makes the split between path tracer and photons exact for every shader that doesn't depend on
 * the ray type, up to slivers (see the notes) and closure sets that depend on the side a vertex is
 * seen from (Backfacing ? Translucent : Diffuse): photons sample only their own side's closures.
 * Mirrors and smooth refraction are deltas that evaluation toward wi can't see: they keep the
 * photon's own weight, with the shading-normal correction and, at refraction, 1 / eta^2 (sampling
 * from the other side changes the solid-angle measure by eta^2).
 *
 * Sharp lobes are weighted the same way: microfacet closures that aren't deltas but have
 * alpha_x * alpha_y below PHOTON_SHARP_ALPHA_SQUARED (roughness below about 0.14). Near the peak
 * of so narrow a lobe float can't resolve the distribution term D from the cosine to the half
 * vector, since 1 - cos^2 moves in steps of about 1e-7 (alpha^2 is 1.6e-7 at roughness 0.02). The
 * camera side's evaluation and the photon's pdf compute D from two different half vectors, so the
 * error of their ratio, of order 1e-7 / alpha^2, doesn't cancel: at roughness 0.02 the caustic
 * read +157% on the CPU and -7% on the GPU, at 0.1 still a few tenths of a percent. The photon's
 * own sample has its value and pdf from one D, so their ratio is exact, and for a microfacet lobe
 * the adjoint is exactly the delta's: the shading-normal correction and 1 / eta^2 at refraction.
 * Where sharp lobes are among the closures, each closure's light is estimated once
 * (photon_bsdf_sample_closure()): a sharp lobe or a delta by its own samples only, with its pick
 * probability, the other closures by theirs with multiple importance among themselves, and their
 * camera-side evaluation leaves the sharp lobes out. At the first scattering vertex a sharp lobe
 * keeps the share of the light that light sampling and BSDF sampling give a camera path there for
 * its closure type: the camera side's light evaluation over its plain sum, in which D cancels.
 *
 * A light's ray visibility (Diffuse, Glossy, Transmission off) and Multiple Importance act where
 * camera paths connect to the light, which for photons is their first scattering vertex: there the
 * camera-side weight is what a camera path gets from that light, light sampling and BSDF sampling
 * weighted as the camera path weights them (photon_closure_sums_light_eval()), a sharp lobe keeps
 * that share for its closure type, and a delta is kept only if a BSDF-sampled ray of its type hits
 * the light (photon_light_reached_by_delta()).
 *
 * Light Path tricks (decision D21; S1, M3.T8-B). While photons render the cut reads its own flag,
 * PATH_RAY_PHOTON_CUT (set after a diffuse bounce and after a rough reflection lobe), in place of
 * the ray's Diffuse bit (CAUSTICS_CUT_VISIBILITY()), while the Light Path node's Is Diffuse Ray
 * (OSL: raytype("diffuse")) reads the ray's own visibility. Both the full and the kept shading of
 * a photon's vertex are a diffuse ray's (Is Diffuse Ray 1, as the camera path's ray from the
 * receiver), the kept one with the flag: a window that is Transparent for diffuse rays and Glass
 * otherwise is Transparent in both, so photons cross it as camera paths' diffuse rays do and store
 * nothing there. Where the kept closures still include a type the full ones lack, kept follows
 * full at that vertex (photon_kept_has_other_closures(), a guard now). Other uses of the ray type
 * stay approximate: shaders that only re-weight closures by it (where the kept sample weight of a
 * closure type, or of a delta, exceeds the full one by more than 4x, kept follows full for it:
 * PHOTON_LIGHT_PATH_MAX_KEPT_RATIO), the other Light Path outputs (on the camera side, vertices
 * beyond the first are reached by glossy or transmission rays, and a vertex reached by a rough
 * glossy ray reads Is Diffuse Ray 0 where the photon's shading reads 1; the depth outputs read the
 * photon's own bounce counts), and OSL raytype(), which doesn't flag the shader, so its closure
 * swaps are missed at mirrors and smooth refraction.
 *
 * Smooth thin-walled glass (decision D35). For non-camera rays stock makes its transmission a
 * transparent closure (bsdf_thin_glass_transmission_setup()), which the caustics switches would
 * remove with the rest of the glass. With photons on it stays (svm/closure.h and
 * osl_closure_thin_glass_setup(), the only two changes to stock shading), with the weight it has
 * with caustics on: the pane's transmittance, inter-reflections included, and under a Principled
 * Coat the attenuation by the coat's albedo, which the cut would drop with the coat (decision
 * D37). So after a diffuse bounce camera paths still see through thin windows and get light
 * through them by rays that hit an emitter or the world, as with caustics on; the reflection is
 * cut and comes from photons. The photon's kept shading runs the same code, so a crossing scales
 * the kept and the full throughput alike (up to rounding) and leaves nothing for the photons to
 * store. That holds without a cut layer above the pane other than the SVM Principled Coat, and
 * without a Light Path node.
 *
 * A camera path at a bounce limit is shaded without closures: stock's coat then has no albedo
 * (unless the material emits, which keeps closure memory) and the pane, whose transparent closure
 * still passes the path, has its full transmittance. The SVM hunk does the same (without it the
 * floor of a coated wall window read -0.25%, and -2.5% with Diffuse Bounces 1).
 *
 * Stock difference (by reading, not measured yet): every shadow ray is shaded without closures
 * too (surface_shader.h), so stock's light sampling crosses a coated thin pane at its full
 * transmittance, while its BSDF-sampled ray gets the coat's attenuation; Sheen over a thin pane
 * is the same (bsdf_sheen_setup()). Photons use the BSDF-sampled ray's factor, so at a rough or
 * diffuse first scattering vertex behind such a pane stock reads brighter by about the
 * light-sampled share times the coat's (or sheen's) albedo: some 4-9% for a sun through a coated
 * window onto rough metal. A stock difference of D40's kind.
 *
 * Limit: photons cross a coated pane with the coat's attenuation also where the camera path that
 * gathers them reaches its limit at their first scattering vertex, which only the gather knows.
 * Such photons are too dark by the coat's albedo (4-9%). It takes a limit that low on a path with
 * a caustic: with Diffuse Bounces 1 the window's floor reads -0.26%, at 8 within noise.
 *
 * Limit: an OSL layer() above a smooth thin pane (Principled's Coat with Open Shading Language on,
 * or a coat built from OSL closures) is cut as a
 * whole and no longer attenuates the pane, so a diffuse ray of a camera path that crosses the
 * pane to an emitter or the world gets too much light (about 4% at normal incidence for an IOR
 * 1.5 layer). Light that reaches the pane after a photon's first scattering vertex is right: the
 * photons store the (negative) difference. Principled's Sheen isn't cut and needs nothing.
 *
 * Limit (stock behaviour under the cut, as with the caustics switches off): a camera ray that hits
 * a coated emissive Principled surface after a diffuse bounce, or after a scatter in a homogeneous
 * medium with Volume Caustics on, is shaded with the coat cut, so the surface emits without the
 * coat's attenuation (principled_bsdf_emission()), while light sampling evaluates the emission
 * without a ray type, coat included (light_sample_shader_eval_forward()). Multiple Importance then
 * mixes two different integrands: what such an emitter lights reads brighter than its attenuated
 * emission by up to the coat's albedo times the BSDF-sampled share. Photons emit as light sampling
 * evaluates it, attenuated.
 *
 * Limit: deltas and sharp lobes use the photon's side of the shading. That is exact for their
 * Fresnel terms, but what depends on the side scales them at the photon's angle instead of the
 * camera's: a node (a Backfacing mix into a smooth Glass), Principled's coat and sheen albedos
 * above a smooth or sharp lobe, and for sharp lobes the multi-GGX energy scale (below 0.02% for
 * glass up to roughness 0.14).
 *
 * Limit (decision D29): Bump Map Correction, a material setting that is on by default and needs no
 * bump map, only smooth shading on a coarse mesh, bends a closure's normal by the arriving
 * direction (maybe_ensure_valid_specular_reflection()) when that direction is within about twice
 * the angle between N and Ng of grazing. The path-traced sub-path and the photon's are then not
 * each other's reverse: light that path tracing gets by reflection or total internal reflection
 * there can be missing from photons, and refracted light is distributed differently. In the bottle
 * room 4 pixels are 39% darker than path tracing and a face seen through the glass 2% darker.
 * Workaround: a finer mesh, or Bump Map Correction off on the caster's material.
 *
 * Closures the cut never touches. The cut drops glossy and transmission closures for diffuse rays,
 * but not all of them: SVM's hair closures (Hair BSDF, Principled Hair) stay, and with Open
 * Shading Language the singular reflection() and refraction(), a smooth thin glass without
 * transmission and phong_ramp() (osl_closure_skip() tests the glossy label only; OSL's hair
 * closures are cut). A camera path that bounces off one of these after a diffuse bounce goes on
 * by a glossy or transmission ray, so without the cut at its next vertex: path tracing keeps the
 * caustics made or seen by way of them, as in stock, and photons must not store that light. So a
 * photon carries a third throughput, what a camera path with the cut gets when it arrives by a
 * glossy or transmission ray after a diffuse bounce (uncut: no cut at the photon's last vertex,
 * the cut again after each diffuse bounce beyond it, no gather). At every vertex the kept and
 * the uncut throughput continue from the kept one for the share of the camera path's sampling
 * toward the light side that makes a diffuse ray, and from the uncut one for the rest
 * (photon_camera_side_glossy_share()); the kept shading says which closures are left, so there
 * is no list of types. Transparent closures and ray portals keep the ray's type. Diffuse,
 * translucent, sheen, velvet and toon diffuse closures are never cut either, and make the
 * diffuse rays after which the cut applies. Only scenes with such a closure (SVM hair closures, or
 * Open Shading Language, KernelPhotonEmit::cut_keeps_glossy) compute that share. Limit: the share
 * counts every glossy sample, whichever ray kinds see the previous vertex, so with object ray
 * visibility, a vertex with both kinds of lobes and hair or OSL together it can be off.
 *
 * Subsurface scattering. A camera path that picks a subsurface closure walks inside the object
 * and comes out at an exit point, where stock sets up a diffuse closure and collects the light
 * that arrives there. If no diffuse bounce came before the entry, that exit point is the path's
 * first diffuse vertex: it gathers there, with the exit's closure and the path's throughput (the
 * second photon block in integrate_surface()), and the ray sampled from the exit is a diffuse ray,
 * so the cut applies from there on. The gather at the entry point serves the surface's own
 * diffuse closures. Photons are stored on every surface with a diffuse closure or a BSSRDF.
 * Burley subsurface is a diffuse closure for a camera path after a diffuse bounce
 * (bssrdf_setup()), so for photons too: they are stored and bounce on. Photons don't run Random
 * Walk either: it becomes a diffuse closure with the BSSRDF's weight and normal (decision D41,
 * photon_bssrdf_to_diffuse()), on the photon's side and on the camera side of each vertex alike,
 * so a photon is stored there and bounces on as off a diffuse surface. Nothing is counted twice,
 * and the light a marble table scatters back out makes its caustics (a glass on it). What the
 * stand-in gets wrong: light that crosses a thin or backlit object comes out on the lit side
 * instead of the far one, the spread over the scattering radius is missing, and so is the walk's
 * loss on open meshes; the walk's interface (its IOR and Fresnel) is ignored, and the stand-in's
 * sample weight is the weight's average, where stock's BSSRDF has the average times its scattering
 * channels (usually 3, bssrdf_setup()), so next to other closures it is picked less often than a
 * camera path picks the walk.
 *
 * Ray portals. A photon that picks a Ray Portal closure goes on from the closure's position along
 * its direction, with the closure's weight over the probability of picking it, as a camera path
 * does (integrate_surface_ray_portal()), and counts it as a transparent bounce. Light sampling's
 * shadow ray is blocked by a portal (shade_shadow.h) and a camera ray that comes out of one hits
 * a light with weight one (PATH_RAY_MIS_SKIP), so through a portal before its first scattering
 * vertex a photon carries only the light of BSDF-sampled rays, unweighted. Coming out at another
 * place, the photon starts 1e-5 max(1, |P.x|, |P.y|, |P.z|) away and can't hit the surface it
 * comes out on there; a camera ray starts at distance 0 and can (integrate_surface_ray_portal()).
 * So a pair whose exit lies on the twin's surface differs when the twin's back isn't transparent:
 * camera rays meet that back, photons pass. Limit: this is the reverse of a camera path only for
 * portals in matching pairs (A sends to B, B sends back along the opposite direction with the same
 * weight) whose other sides don't let rays through where light going the other way is sent on (a
 * Transparent back): a camera ray crossing that back has no photon path in reverse. A test pair
 * with black backs and exits 1 mm past the twin matches path tracing (floor -0.02%, z -1.4); with
 * Transparent backs and exits on the twin it reads 1.4% dark on the floor. A camera path reaches
 * the light by the ray that leaves the portal on the light's side, so through a portal before the
 * first scattering vertex a Soft Falloff light and a light shader that isn't constant are
 * evaluated where the photon met that portal (photon_light_connect() from there). Through a
 * one-way portal photons carry light where camera paths get none, and the other way round.
 *
 * Bounce limits (Light Paths and a light's Max Bounces).
 * A caustic path is a camera path read backwards. The camera path reaches the photon's surface xn,
 * bounces there (the receiver's bounce: a diffuse reflection if it arrives on the photon's side,
 * else a transmission), makes the photon's bounces in reverse, xn-1 ... x2, and connects to the
 * light at the photon's first scattering vertex x1, by light sampling or by a bounce whose ray
 * hits the light. Photon light is used only where stock path tracing lets that camera path
 * connect:
 * - path_state_next() counts each bounce by kind (total, diffuse, glossy, transmission) and sets
 *   PATH_RAY_TERMINATE_AFTER_TRANSPARENT when a count reaches its limit (the kernel's limits are
 *   the Light Paths values plus one). The next surface is then shaded without closures
 *   (surface_shader_eval()), so it neither samples a light nor bounces, while the ray of the
 *   bounce that reached the limit still hits lights. So every count on arrival at x1 must be
 *   below its limit.
 * - A transparent crossing sets PATH_RAY_TERMINATE_ON_NEXT_SURFACE once the transparent count
 *   reaches transparent_max_bounce (no plus one, but the first crossing counts as 1, so a limit of
 *   0 acts as 1 there): a path arrives alive at x1 with T crossings if T is 0 or below the limit.
 *   Past x1, light sampling's shadow ray passes at most limit - T transparent surfaces
 *   (integrate_shadow_max_transparent_hits()), a BSDF-sampled ray max(limit, 1) - T.
 * - A light's Max Bounces applies to light sampling only (light_sample(): the total count at x1
 *   must not exceed it); a BSDF-sampled ray hits the light whatever its count.
 * Where light sampling and BSDF sampling differ (a light's Max Bounces, a transparent limit of
 * 0), photons follow light sampling at a non-singular x1 and BSDF sampling at a singular x1 (a
 * mirror or smooth refraction, which only BSDF sampling reaches). Limit: past a light's Max
 * Bounces, path tracing still gets the BSDF-sampled share of the light at a rough or diffuse x1
 * (with multiple importance sampling), photons nothing. The same holds for World > Max Bounces
 * when the world has a background light (photon_light_bounces_allow()): past it the whole photon
 * is dropped, while path tracing keeps the share of rays that leave the scene. A world without a
 * background light has no such limit, for photons as for path tracing.
 *
 * Limit: the record counts each of the photon's bounces after x1 by the label of the direction
 * the photon sampled there, the camera path by the closure it picks. At a vertex with several
 * lobes (Principled) under a per-kind limit that binds (Glossy 0), the two split the vertex's
 * light between the kinds differently. Total limits and single-lobe vertices are exact.
 *
 * Example: Light Paths Total 2, a glass pane on a floor seen directly. The photon refracts at the
 * pane's two faces x1 and x2 and lands on the floor x3. The camera path has no bounces at x3; the
 * floor's bounce and x2's make 2 on arrival at x1, below the limit of 2 + 1, so the caustic
 * renders. With Total 1 it doesn't, in path tracing as with photons. Seen through a mirror, the
 * camera path has one glossy bounce more: Total 3 and Glossy 1 are then needed.
 *
 * KernelPhoton holds the photon's counts after x1, the gather tests each photon against the
 * camera path's counts (photon_gather_bounces_allow()), and the trace stops where no camera path
 * could use its photons any more (photon_trace_bounces_allow()).
 *
 * Caustic bounce limits (Caustics > Max Bounces, M3.10.T1, D112): besides the above, a photon is
 * used only while its own glossy and transmission counts after x1 are within the caustic limits
 * (photon_caustic_bounces_allow()), whatever the camera path's counts. For a caustic seen directly
 * on an opaque diffuse surface or in a volume that is the Light Paths rule with those values (a
 * translucent or rough glossy receiver adds its own bounce in Light Paths only), while camera
 * paths keep the Light Paths limits for the glass itself and for caustics seen through it.
 * Example: a solid glass prism in sunlight. Its rainbow (sun -> x1 into the prism -> x2 out ->
 * floor) has one transmission after x1 and passes Transmission 1; the same light reaching the
 * prism off the floor (sun -> x1 on the floor -> in -> out -> floor) has two and doesn't. The
 * trace tests the limits after each bounce, so every stored photon passes them.
 *
 * Object ray visibility, a light's Cast Shadow, light and shadow linking (decision D30: as stock).
 * Segment k of the photon runs from x(k-1) to xk (x0 on the light). The camera path runs it
 * backwards with the ray of its bounce at xk: a diffuse reflection (D), a glossy reflection,
 * mirrors included (G), or any transmission (T), which tests only Transmission visibility
 * (path_state_ray_visibility()). On the light segment light sampling's shadow ray at x1 (S) is a
 * fourth kind. Kind D, G or T sees an object that has its visibility bit; S sees one that is
 * visible to shadow rays and not skipped by the light's shadow linking, if the light casts
 * shadows. A BSDF-sampled ray never hits a shadow-linked light: stock traces a dedicated shadow
 * ray to it, which photon_light_segment_kinds_seeing() mirrors. Each segment carries the set of
 * kinds that can still carry its light (PhotonRayKind): all four on the light segment, and on
 * segment k >= 2 the kinds that see the object at x(k-1). Photons trace with every bit a kind uses
 * and the camera's (PHOTON_TRACE_VISIBILITY). At a surface, the kinds that see it interact with
 * it, the others pass it untouched; if both can carry light, the photon picks one with probability
 * 1/2 and weight 2 (one random number, PHOTON_RNG_PASS_BASE, drawn only there). Passing is no
 * bounce. Interacting, a transparent closure continues the segment for the kinds that see the
 * surface (on the light segment without S if the material has Transparent Shadows off, which
 * blocks shadow rays, and without any kind toward a shadow-linked light, which every ray reaches
 * by a shadow ray); a scattering ends it, weighted by the part of the camera's closure sampling
 * toward wi whose ray kind can carry the segment (photon_closure_sums_total()), and at x1 by light
 * sampling only if S can and by BSDF sampling only for those kinds
 * (photon_closure_sums_light_eval()); a delta is kept only if its own kind can. At x1 the light
 * must also be linked to x1's object (light_link_object_match()); where the caustic lands doesn't
 * matter. A photon is stored only if a diffuse reflection or a transmission at the receiver can
 * carry it, and the record says which (PHOTON_FLAG_NO_REFLECT_RECEIVER,
 * PHOTON_FLAG_NO_TRANSMIT_RECEIVER, tested in the gather); the receiver's own visibility is the
 * camera path's business, but nothing is stored on objects that no camera ray can reach. So an
 * object visible only to the camera gets caustics, an object with Shadow off still blocks what
 * bounces see, and a shadow-only blocker (a hidden light blocker) blocks only light sampling:
 * through smooth glass, which camera paths reach the light through by a transmission ray, it
 * blocks nothing. Volume Scatter visibility counts only with Volume Caustics (below).
 *
 * Volumes. A photon carries a volume stack as camera paths do. It starts with the world's volume
 * and, for an emitter that may lie inside a volume object (bounds, decided on the host), the
 * volume objects around its start point, found by stock's tracing (photon_volume_stack_init());
 * a mesh emitter whose own material has a volume is inside it exactly when the photon leaves on
 * the back of its triangle (photon_volume_stack_set_emitter()), which holds for a closed mesh: an
 * open emissive mesh with a volume dims the photons that leave its back side. It enters or
 * leaves a volume where it crosses a volume-only boundary and at every transmission through a
 * surface whose shader has a volume (volume_stack_enter_exit()). Every segment, every throughput
 * alike, is multiplied by the transmittance that stock's shadow ray gets through
 * the same volumes (photon_volume_transmittance(), which calls
 * integrate_transparent_volume_shadow()): exact for homogeneous volumes, an unbiased estimate by
 * null scattering for heterogeneous ones, ray marching with Volumes > Biased. Light sampling at
 * the first scattering vertex gets that transmittance directly; a BSDF-sampled ray through a
 * scattering volume either scatters there, and is then no hit any more, or goes on with a weight
 * whose expectation is that transmittance; through an absorbing volume it gets the same factor.
 * Suns and the world: stock's rays to them run to infinity, so their photons, which start outside
 * the scene, also get the world volume's transmittance from the start point outward. A
 * homogeneous world volume lets none of their light through in the channels it attenuates at all
 * (no photons), a heterogeneous one gets stock's estimate over that infinite segment (density
 * samples spread along it). Scenes without volumes do none of this (KERNEL_FEATURE_VOLUME).
 *
 * Stock difference (decision D39): where a lamp or the world is reached from inside a volume,
 * stock's Russian roulette darkens the BSDF-sampled share of its light, so photons read brighter
 * than path tracing there (the caustic by 26% in a test with absorbing fog around the scene).
 * Path-traced references for such scenes need Min Light Bounces high.
 *
 * Stock difference (decision D40): for rough refraction stock's light-sampled result is brighter
 * than its own BSDF-hit result (bsdf_microfacet_eval() returns light for direction pairs no
 * microfacet refracts; a frosted pane at roughness 0.6 casts a 6% brighter caustic). Photons equal
 * the hit result, so against a lamp they read darker by that amount. References for rough-glass
 * casters use an emitter without light sampling.
 *
 * Motion blur (decision D42). With motion blur on, each photon draws its own time once, from the
 * camera's shutter distribution (photon_time_sample()), and uses it everywhere a time goes: its
 * rays, the shading at its vertices, the emitter's shading, a mesh emitter's triangle and the
 * light connection at its first scattering vertex, and the volume stack at its start. Lamps and
 * the world have no motion in Cycles (KernelLight has no motion, light sampling no time), only
 * their shaders see the time. The gather ignores time: a camera path at time t collects photons
 * of every time. That is exact when the light side holds still during the shutter (the lights,
 * casters and receiver: a camera moving through a still scene) or the camera side does (the
 * camera, the receiver and what lies between them: moving or deforming glass, a moving glowing
 * mesh, seen by a still camera on a still floor, not through that glass). Limits: when both sides
 * move (a tracking shot that follows moving glass, or a caustic seen through the moving glass
 * itself, which is on both sides) the caustic is smeared along the glass's path and again by the
 * camera side; a receiver that moves along its normal (a rising floor) loses the caustic once it
 * moves farther than the gather's half thickness, since photons of other times land above or
 * below the disk the camera path gathers in; with rolling shutter a photon's time is that of a
 * random image row, so each row gets the frame's mix of times instead of its own, and with a
 * render border that mix is still the full frame's. Without motion blur every photon's time is
 * 0.5, as for camera rays.
 *
 * Without Volume Caustics, photons are dimmed by volumes, never scattered. A volume scatter on a
 * camera path clears the Diffuse visibility bit (path_state_next()), so the cut doesn't apply
 * after one, and the gather stays at the first diffuse surface vertex (no diffuse bounce before
 * it, PATH_RAY_DIFFUSE_ANCESTOR): beams, caustics seen in fog and light that fog scatters onto
 * glass from a diffuse surface stay path-traced, and nothing is counted twice. Lost are the paths
 * whose caustic part needs a photon to scatter: the camera path is cut at a glossy or transmission
 * vertex after a diffuse bounce and the light side beyond has a volume scatter (L ... V ... S D
 * ... E: the caustic of light that fog has scattered toward the glass), and caustic light that a
 * volume scatters between two diffuse vertices (L S D V D ... E, gathered at the second D). Under
 * fog, caustics have the brightness of the unscattered light.
 *
 * Volume Caustics (decision D46, a setting, off by default) act only in a scene with a used volume
 * shader that can scatter (shader_graph_volume_can_scatter(): Volume Scatter, Volume Coefficients
 * and Principled Volume nodes, and any OSL script node, which can't be told before it runs); in
 * other scenes photons and camera paths run as without the setting. A scatter in a volume then
 * becomes a vertex like a diffuse bounce, for photons and camera paths alike:
 * - Photons scatter. On a segment whose volumes are all homogeneous (H) and scatter, a photon
 *   samples a distance and a direction as a camera path does (photon_volume_sample(), one 4D
 * random number per step). On a segment whose stack holds a heterogeneous volume (X: smoke,
 * textured density), mixed stacks included, it flies by stock's null scattering: delta tracking
 * against the volume octrees' majorants, with stock's scatter probability and weights at each
 * tentative collision (photon_volume_sample_heterogeneous()). Either way it counts a volume bounce
 * and is stored there with full - kept as at a surface (a volume photon, with Casters: Selected
 * only after a caster and in volumes that receive), its flux taken without the scattering
 *   coefficient. Volumes that only absorb dim it by their transmittance, as without the setting:
 *   heterogeneous absorption alone keeps M2's dimming.
 * - The cut. A camera ray that leaves a scatter in a volume is cut as a diffuse ray is: the
 * scatter sets PATH_RAY_VOLUME_CAUSTICS (integrate_volume_phase_scatter()), and closure setup
 * reads CAUSTICS_CUT_VISIBILITY(), which adds the Diffuse bit while the flag is set and the ray
 * has the Volume Scatter bit, i.e. up to the next bounce. So every cut site (SVM, OSL, the coat,
 * the thin-glass hunks) cuts there as after a diffuse bounce, and the photon's kept shading is
 * what such a camera path sees.
 * - Gathers. While the path has no diffuse bounce and the flag isn't set, each camera segment
 *   through a volume that it could scatter in gets the beam estimate: every volume photon within r
 *   of the segment adds T sigma_s phase power / (pi r^2) at its projection on the ray. Through H
 *   with the segment's own coefficients and phase functions (photon_volume_gather()); through X
 *   with sigma_s and the phase functions of the camera's stack evaluated at the projection, and T
 *   from one ratio-tracking walk along the segment, whose running product is an unbiased estimate
 *   at every t at once (integrate_volume_photon_gather_heterogeneous()). A 2D kernel with the
 *   surface gather's radius, so the radius schedule holds unchanged. The surface gather needs the
 *   flag unset too.
 * So each path is counted once, at the camera's first volume scatter or diffuse vertex: by photons
 * if its light side has a cut closure, else by path tracing. The record counts volume bounces as
 * the others (Max Volume Bounces), and the trace goes on while a camera path that scatters at the
 * next vertex could use it. A camera path reaches a photon's previous vertex from a volume scatter
 * by a Volume Scatter ray (PHOTON_KIND_VOLUME), which the photon's segment must carry. At a first
 * scattering vertex in a volume, camera paths get the light by light sampling and by phase-sampled
 * rays, none of it if the light's Volume Scatter visibility is off or the light isn't linked to
 * the stack's last volume (stock's receiver there): photons take it whole otherwise.
 * Volume photons per pass are held to a budget of two per photon path on average: beyond it each
 * is stored with a probability set from the previous pass's count (on the first pass from one per
 * volume bounce), its power divided by it (PhotonCausticsPass::update_volume_budget()).
 *
 * Limits of Volume Caustics:
 * - Volumes > Biased (ray marching): the setting does nothing.
 * - The Light Path node's Is Diffuse Ray reads 0 on a camera ray that leaves such a scatter while
 *   the cut applies to it, and 1 in the photon's kept shading (D21's limit, for shaders that use
 *   it).
 * - At a first scattering vertex in a volume photons take the light whole if any camera ray kind
 *   can carry it; with a light only partly visible from there (Cast Shadow off, a hidden blocker)
 *   camera paths get the share of one connection. With several volumes on the stack, light linking
 *   goes by the last one, as stock's phase-sampled rays do, and Receive by all of them (one with
 *   it off stores nothing).
 * - The beam's kernel blurs it by r across, and volume photons within r of a camera segment on the
 *   other side of a surface along it are gathered (as the surface gather's edge leak); near the
 *   boundary of an X, photons of one side are gathered with the other side's coefficients.
 * - Through X the beam's ratio-tracking walk stops after VOLUME_MAX_STEPS tentative collisions, as
 *   stock's null scattering stops its own walk: photons beyond the last collision keep the
 *   transmittance there, too bright on a very long or dense segment.
 * - A volume shader with a Light Path node: majorants as stock's, estimated for non-camera rays.
 * - Cost: a camera segment visits the grid cells within r of its part inside the volume photons'
 *   bounds, cells of the photons' mean spacing there (2r to 16r, and at least 1/256 of the bounds'
 *   longest side), and every photon in them. Through X it also walks the segment (one shader
 *   evaluation per tentative collision) and evaluates the volume shader once per photon within r.
 *
 * On the GPU (OptiX, M4core T2) volume photons are compact records that carry, in their power, the
 * scattering coefficient where they scattered (photon_volume_record_encode()). The beam finds them
 * by a ray through an acceleration structure over them, built per pass, instead of the volume grid
 * (photon_beam_trace(), kernel_photon_volume.cu), and each photon counts once (checked against a
 * brute-force count with CYCLES_PHOTON_BEAM_CHECK, also in consecutive pieces of a segment as the
 * walk's chunks trace it). Through H the result is the CPU's: the segment's transmittance and
 * phase functions, the photon's scattering coefficient being the segment's own in one medium.
 * Through X the transmittance comes from the same walk, the phase functions are the camera's own,
 * evaluated once per chunk of the walk (photon_beam_chunk_phases()), or a photon's own
 * Henyey-Greenstein g where both are one such lobe, and each photon brings its own scattering
 * coefficient, where the CPU evaluates the camera's stack at each photon's projection. The two
 * agree as the radius shrinks; they also differ where other phase functions vary within a chunk
 * (two volumes of different anisotropy whose densities vary apart, a textured Fournier-Forand),
 * and within r of a boundary between volumes (on both kinds of segment). Where a volume shader has
 * a Light Path node (its coefficients for photons and for camera paths can differ) a photon that
 * scattered in it brings no coefficient, and the beam takes the camera's: the segment's through H,
 * as the CPU, and the chunk's point's through X (PHOTON_FLAG_VOLUME_CAMERA_SIGMA, M3.T5).
 *
 * Limits: at the boundary of a volume object hidden from some ray types, the kinds that see it
 * enter or leave its volume and the others pass, as at a surface; but a stock path keeps a volume
 * that one ray kind entered on its stack when a later ray of another kind leaves it unseen, and
 * the photon's start stack uses camera visibility, as the camera's does. A light with Cast Shadow
 * off inside a volume isn't checked. The stack holds as many volumes as camera paths' does.
 *
 * Limits on the light side, where photons don't do what camera paths do:
 * - Emissive volumes, curves and point clouds emit no photons: with photons on, their caustics
 *   are cut from camera paths and lost.
 * - A Light Path node in the emission shader of a mesh: photons evaluate the shader as light
 *   sampling does (PATH_RAY_EMISSION, no ray type), where a camera ray that hits the surface
 *   evaluates it with its own ray type (decision D21).
 * - A mesh emitter whose emission isn't constant (a texture, Backfacing) is evaluated at the
 *   photon's first scattering vertex, so photons that leave a black part of it are traced that
 *   far for nothing.
 * - A transparent surface between the light and the first scattering vertex: camera paths that
 *   hit the light measure its distance from the last transparent surface, light sampling and
 *   photons from the vertex (a stock inconsistency), so with Multiple Importance a Light Falloff
 *   other than quadratic or a Ray Length in the light's shader can differ.
 * - Receivers inside a sphere light: photons start on the sphere and never reach them.
 * - World photons don't start at portals: they start outside the scene's bounds in every
 *   direction the sky is sampled in, as without portals. That is correct, but in a room lit
 *   through windows most of them hit the outside of the building: tick the casters, so that the
 *   photons aim at them.
 * - A world without a background light has no importance map, so its photons leave in every
 *   direction alike: with an HDRI and Sampling None, the caustics of a small bright sun in it are
 *   noisy. Turn Sampling on.
 * - A world shader that depends on the ray's origin (Object or Camera texture coordinates) is
 *   evaluated at the photon's start point, outside the scene, not at the camera path's vertex.
 * - Fast GI's AO factor on world light (ao_bounces_factor in integrate_background()) isn't
 *   mirrored.
 * - A lamp inside or touching a mesh (a point light in a glass bulb that it pokes through, an
 *   area light lying on a wall): photons start on the lamp's surface, so the mesh blocks them
 *   differently from the rays of camera paths, which start at the shading point.
 * - Shadow catchers: the Shadow Catcher pass gets no photon light (see
 *   integrate_surface_photon_gather()), so caustics that path tracing makes with shadow catcher
 *   objects alone (a catcher that is a mirror) are missing from it.
 * - Path guiding with a light whose ray visibility is partly off: camera paths weight light
 *   sampling against guided BSDF sampling, photons against the unguided BSDF pdf.
 * - Multiple Importance off: camera paths can't hit such a light, so it gives no caustics through
 *   mirrors and smooth refraction, and photons mirror that. A point or spot light of radius 0 or
 *   a sun of angle 0 can't be hit either, but photons do give its caustics (the limit of a small
 *   light), so as the radius or angle goes to 0 such caustics appear suddenly for lights with
 *   Multiple Importance off.
 * - Sharp lobes next to other closures at the first scattering vertex, where the light's ray
 *   visibility or the kinds on the light segment leave camera paths only part of the light (a
 *   light with Glossy or Diffuse visibility off): the sharp lobe's share and the other closures'
 *   share each weight light sampling against BSDF sampling with sums that leave out the other's
 *   closures (photon_camera_side_sums() with PHOTON_SHARP_ONLY or PHOTON_SHARP_SKIP). A camera
 *   path's one-sample cross terms are dropped: a ray sampled from the other closures that reaches
 *   the light with the sharp lobe's value, and the sharp lobe's pdf in such a hit's weight. Of the
 *   order of the lobe's solid angle: about 0.2% of that vertex's light near roughness 0.14, less
 *   below.
 * - A photon path ends at the first photon it can't store, having stored
 *   PHOTON_MAX_STORED_PER_PATH (64) surface photons, or PHOTON_MAX_VOLUME_STORED_PER_PATH (64)
 *   volume photons, and after PHOTON_MAX_PATH_STEPS (1024) steps: the light it would store further
 *   on is lost. The render logs how many paths stopped at the first two limits.
 * - Clamp Direct / Indirect (decision D26) and Filter Glossy don't apply to photon light: stock's
 *   own caustic was 46% dimmer with Filter Glossy 1.0 in M2.T7's test, the photons' unchanged.
 *
 * Notes: weights divide by the pdf of the photon's side, whose diffuse samplers reject directions
 * below Ng that the closures still evaluate (a sliver at the shading terminator, negligible). */

#pragma once

#include "kernel/bvh/bvh.h"

#include "kernel/geom/shader_data.h"

#include "kernel/integrator/intersect_volume_stack.h"
#include "kernel/integrator/path_state.h"
#include "kernel/integrator/photon_caustics.h"
#include "kernel/integrator/shade_shadow.h"
#include "kernel/integrator/shade_surface.h"
#include "kernel/integrator/surface_shader.h"
#include "kernel/integrator/volume_stack.h"

#include "kernel/light/area.h"
#include "kernel/light/light.h"
#include "kernel/light/point.h"
#include "kernel/light/sample.h"
#include "kernel/light/spot.h"

#include "kernel/sample/mapping.h"
#include "kernel/sample/sobol_burley.h"

#include "kernel/util/lookup_table.h"

#ifdef __PHOTON_SPLIT__
#  include "kernel/integrator/photon_split_types.h"
#endif

CCL_NAMESPACE_BEGIN

/* Upper bound on surface interactions along one photon path, transparent ones included. */
#define PHOTON_MAX_PATH_STEPS 1024

/* The origin of a photon's next ray (M3.6.T3 item 4; M3.6.T0's F2). Stock's
 * integrate_surface_ray_offset() tests whether the ray from the float-rounded hit point P still
 * passes through P's own triangle. Where it doesn't, it moves P along sd->Ng, the side the path
 * arrived from, by up to 256 float steps per axis (ray_offset()). A refracted ray then starts on
 * the wrong side and crosses the surface once more. A camera path only loses sharpness by that
 * (glass weighs 1 per crossing), but a photon's power takes 1/eta^2 per refraction, so an
 * unpaired crossing gives x0.44 or x2.25. The test fails about never near the origin and often
 * far from it, where a float step is a good part of a triangle: stored power x1.08 at 10 km,
 * x1.32 at 30 km (M3.6.T2).
 *
 * A photon's ray keeps its line instead and starts further along it, where it is
 * PHOTON_RAY_START_STEPS float steps off the surface it left: beyond the crossing of the
 * neighbouring triangle that the rounding of P put in its way. Steps along the normal (stock's
 * 256, or 16 to the leaving side) move the ray sideways: a float step is 2 mm at 30 km and far
 * coarser in x and y than in z there, so 16 of them shift a ray by up to 3 cm and a glass
 * sphere's focus by 7 mm. Where stock's test passes, P is unchanged, as in stock. A float step
 * here is that of the largest coordinate of P and of the triangle left
 * (photon_ray_start_size()). */
#define PHOTON_RAY_START_STEPS 2.0f
/* A grazing ray starts at most this many times further along. */
#define PHOTON_RAY_START_MAX_SLOPE 32.0f

/* The size whose float step sizes a photon's ray start where stock's self test fails: the largest
 * coordinate of P and of the triangle's vertices in world space (M3.6.T3F item 6). A ray's
 * crossing of a triangle is computed from the triangle's vertices, so it is right only to their
 * float step. On a large triangle near the origin (a tilted water plane of 40 m to 4 km through
 * it) P's own step, 1e-7 m at 1 m, lay far inside that error, and 2% to 10% of these starts hit
 * the coplanar neighbour again at t < 1e-5. Far from the origin P and the vertices share a float
 * step: the start is unchanged there. The vertices are read as stock's test reads them (its
 * failing branch is a triangle's: stock returns P for every other primitive).
 *
 * Out of line (ccl_photon_outline): stock's test fails about never near the origin (148 of 45
 * million starts on the sphere scene), and with this read inline in photon_surface_ray_offset()
 * the CPU compiled the whole trace's float math in another order (16% of one pass's photon records
 * moved by a few float steps); out of line the CPU's photon records are c666f9b8dad's bit for bit
 * wherever the step is unchanged. */
ccl_photon_outline float photon_ray_start_size(KernelGlobals kg,
                                               const ccl_private ShaderData *sd,
                                               const float3 P)
{
  float3 verts[3];
  if (sd->type == PRIMITIVE_TRIANGLE) {
    triangle_vertices(kg, sd->object, sd->prim, verts);
  }
  else {
    motion_triangle_vertices(kg, sd->object, sd->prim, sd->time, verts);
  }
  if (!(sd->object_flag & SD_OBJECT_TRANSFORM_APPLIED)) {
    const Transform tfm = object_get_transform(kg, sd);
    verts[0] = transform_point(&tfm, verts[0]);
    verts[1] = transform_point(&tfm, verts[1]);
    verts[2] = transform_point(&tfm, verts[2]);
  }
  return reduce_max(max(max(fabs(P), fabs(verts[0])), max(fabs(verts[1]), fabs(verts[2]))));
}

/* Forced inline (M3.6.T3 item 4e), as stock's test is. In the OptiX photon module
 * ccl_device_inline is a hint (device/optix/kernel_photon.cu), and the compiler kept this function
 * out of line: a call at every surface hit of the trace, where 4208c284942 had stock's test
 * inline, and other inlining choices of the module moved with it. The photon trace cost 1.8% more
 * without fog and 3.4% to 5.0% more with Volume Caustics. */
ccl_device_forceinline float3 photon_surface_ray_offset(KernelGlobals kg,
                                                        const ccl_private ShaderData *sd,
                                                        const float3 P,
                                                        const float3 D)
{
  const float3 stock = integrate_surface_ray_offset(kg, sd, P, D);
  if (stock.x == P.x && stock.y == P.y && stock.z == P.z) {
    return stock;
  }
  const float step = photon_float_step(photon_ray_start_size(kg, sd, P));
  const float slope = 1.0f / max(fabsf(dot(D, sd->Ng)), 1.0f / PHOTON_RAY_START_MAX_SLOPE);
  return P + D * (PHOTON_RAY_START_STEPS * step * slope);
}

#ifdef __KERNEL_OPTIX__
/* The photon trace on OptiX (kernel/device/optix/kernel_photon.cu): one ray generation thread per
 * photon path, which appends its photons to the batch's output with their keys
 * (KernelPhotonBatch, photon_gpu_store()). */
ccl_device_inline ccl_global KernelPhotonBatch *photon_gpu_batch()
{
  return (ccl_global KernelPhotonBatch *)kernel_params.photon_batch;
}

/* An image texture lookup of the photon trace missed the image cache: the host loads the tiles
 * and traces the batch again (PhotonCausticsGPU::trace_batch()). */
ccl_device_inline void photon_gpu_cache_miss()
{
  atomic_fetch_and_add_uint32(&photon_gpu_batch()->counters[PHOTON_GPU_COUNTER_CACHE_MISS], 1);
}

/* Shader evaluations of the photon trace are calls of their own on the GPU, one copy each:
 * kernel_photon.cu doesn't force inlining, and each inlined copy of the shader interpreter would
 * make the module much larger (with OptiX's default of inlining everything, its compile took over
 * 20 GB of memory). They also count image cache misses. */
template<uint64_t node_feature_mask, typename ConstIntegratorGenericState>
ccl_device_noinline void photon_surface_shader_eval(KernelGlobals kg,
                                                    ConstIntegratorGenericState state,
                                                    ccl_private ShaderData *ccl_restrict sd,
                                                    ccl_global float *ccl_restrict buffer,
                                                    const PathRayVisibility path_visibility,
                                                    const uint32_t path_flag)
{
  surface_shader_eval<node_feature_mask>(kg, state, sd, buffer, path_visibility, path_flag);
  if (sd->runtime_flag & SR_CACHE_MISS) {
    photon_gpu_cache_miss();
  }
}

#  ifdef __VOLUME__
template<const bool shadow, typename ConstIntegratorGenericState>
ccl_device_noinline void photon_volume_shader_eval(KernelGlobals kg,
                                                   ConstIntegratorGenericState state,
                                                   ccl_private ShaderData *ccl_restrict sd,
                                                   const PathRayVisibility path_visibility,
                                                   const uint32_t path_flag)
{
  volume_shader_eval<shadow>(kg, state, sd, path_visibility, path_flag);
  if (sd->runtime_flag & SR_CACHE_MISS) {
    photon_gpu_cache_miss();
  }
}
#  endif

ccl_device_noinline ShaderEvalResult
photon_light_sample_shader_eval_forward(KernelGlobals kg,
                                        IntegratorState state,
                                        const int light_id,
                                        const float3 ray_P,
                                        const float3 ray_D,
                                        const float t,
                                        const float time,
                                        ccl_private Spectrum &r_eval)
{
  const ShaderEvalResult result = light_sample_shader_eval_forward(
      kg, state, light_id, ray_P, ray_D, t, time, r_eval);
  if (result == SHADER_EVAL_CACHE_MISS) {
    photon_gpu_cache_miss();
  }
  return result;
}

/* The batch path of photon path `photon_index` of the pass `emit` (KernelPhotonBatch): with an
 * order (the sorted megakernel) not the index of the thread that traces it. */
ccl_device_inline uint photon_gpu_batch_path(const ccl_private KernelPhotonEmit *emit,
                                             const uint photon_index)
{
  const ccl_global KernelPhotonBatch *batch = photon_gpu_batch();
  uint index = photon_index - batch->path_offset;
  if (batch->emits != nullptr) {
    index += uint(emit - batch->emits) * batch->paths_per_pass;
  }
  return index;
}

/* M3.6.T3 item 5, the sorted megakernel: a photon path's sort key from its emission sample, so
 * that the threads of a warp trace paths that start alike (KernelPhotonBatch::perm). */
ccl_device_inline uint photon_sort_spread3(uint v)
{
  v &= 0x3ffu;
  v = (v | (v << 16)) & 0x030000ffu;
  v = (v | (v << 8)) & 0x0300f00fu;
  v = (v | (v << 4)) & 0x030c30c3u;
  v = (v | (v << 2)) & 0x09249249u;
  return v;
}

ccl_device_inline uint photon_sort_spread2(uint v)
{
  v &= 0xffffu;
  v = (v | (v << 8)) & 0x00ff00ffu;
  v = (v | (v << 4)) & 0x0f0f0f0fu;
  v = (v | (v << 2)) & 0x33333333u;
  v = (v | (v << 1)) & 0x55555555u;
  return v;
}

/* The key: the emitter (2 bits, the fourth and later emitters share one value), then the first
 * ray's direction and the point q of its line nearest the scene bounds' centre, interleaved, in
 * the emitter's layout (PhotonSortLayout). Any key gives the same photons; a better one gives
 * warps whose paths end together. */
ccl_device_inline uint photon_sort_key(const ccl_private KernelPhotonEmit *emit,
                                       const uint layout,
                                       const int light_index,
                                       const float3 P,
                                       const float3 D)
{
  const float3 c = emit->bounds_center;
  const float r = fmaxf(emit->bounds_radius, 1e-6f);
  const float3 q = saturate(((P + D * dot(c - P, D)) - c) * (0.5f / r) + make_float3(0.5f));
  const uint e = uint(min(light_index, 3)) << 30;
  if (layout == PHOTON_SORT_POSITION) {
    return e | (photon_sort_spread3(uint(q.x * 1023.0f)) |
                (photon_sort_spread3(uint(q.y * 1023.0f)) << 1) |
                (photon_sort_spread3(uint(q.z * 1023.0f)) << 2));
  }
  /* The direction on the octahedral map. */
  const float inv_l1 = 1.0f / fmaxf(fabsf(D.x) + fabsf(D.y) + fabsf(D.z), 1e-12f);
  float ox = D.x * inv_l1;
  float oy = D.y * inv_l1;
  if (D.z < 0.0f) {
    const float tx = (1.0f - fabsf(oy)) * ((ox >= 0.0f) ? 1.0f : -1.0f);
    const float ty = (1.0f - fabsf(ox)) * ((oy >= 0.0f) ? 1.0f : -1.0f);
    ox = tx;
    oy = ty;
  }
  ox = saturatef(ox * 0.5f + 0.5f);
  oy = saturatef(oy * 0.5f + 0.5f);
  if (layout == PHOTON_SORT_BALANCED) {
    const uint d = photon_sort_spread2(uint(ox * 63.0f)) |
                   (photon_sort_spread2(uint(oy * 63.0f)) << 1);
    const uint p = photon_sort_spread3(uint(q.x * 63.0f)) |
                   (photon_sort_spread3(uint(q.y * 63.0f)) << 1) |
                   (photon_sort_spread3(uint(q.z * 63.0f)) << 2);
    return e | (d << 18) | p;
  }
  const uint d = photon_sort_spread2(uint(ox * 255.0f)) |
                 (photon_sort_spread2(uint(oy * 255.0f)) << 1);
  const uint p = photon_sort_spread3(uint(q.x * 15.0f)) |
                 (photon_sort_spread3(uint(q.y * 15.0f)) << 1) |
                 (photon_sort_spread3(uint(q.z * 15.0f)) << 2);
  return e | (d << 12) | p;
}

/* An emitter's key layout, from the measured sweep of M3.6.T3 item 5 (photon ms per 1M paths,
 * direction key / position key / index order):
 * - a sun and the world: the position key (sun 10.3 / 8.3 / 12.6, sky 13.3 / 11.1 / 15.6). Their
 *   rays through one point of the scene come from few directions, so the point q names the ray;
 * - a point or spot light, a mesh emitter, an area lamp: the direction key (point 7.95 / 11.6 /
 *   12.5, mesh 8.5 / 12.2 / 12.8, area 8.7 / 12.2 / 12.8);
 * - an area lamp with a narrow spread (tan(spread / 2) under KernelPhotonBatch::sort_narrow_tan,
 *   the host's PHOTON_GPU_SORT_NARROW_DEG): the position key, as its rays share one direction. */
ccl_device_inline uint photon_sort_emitter_layout(KernelGlobals kg,
                                                  const float narrow_tan,
                                                  const int light_id,
                                                  const bool is_world,
                                                  const bool is_mesh)
{
  if (is_world) {
    return PHOTON_SORT_POSITION;
  }
  if (is_mesh) {
    return PHOTON_SORT_DIRECTION;
  }
  const ccl_global KernelLight *klight = &kernel_data_fetch(lights, light_id);
  if (klight->type == LIGHT_SUN) {
    return PHOTON_SORT_POSITION;
  }
  if (klight->type == LIGHT_AREA && klight->area.tan_half_spread < narrow_tan) {
    return PHOTON_SORT_POSITION;
  }
  return PHOTON_SORT_DIRECTION;
}

/* A key launch's end (KernelPhotonBatch::sort_keys): the path's key from its emission sample.
 * Not inlined: the trace's own code stays as it is without the launch. */
ccl_device_noinline void photon_gpu_sort_key_store(KernelGlobals kg,
                                                   const ccl_private KernelPhotonEmit *emit,
                                                   const uint photon_index,
                                                   const int light_index,
                                                   const int light_id,
                                                   const bool is_world,
                                                   const bool is_mesh,
                                                   const float3 P,
                                                   const float3 D)
{
  ccl_global KernelPhotonBatch *batch = photon_gpu_batch();
  uint layout = batch->sort_layout;
  if (layout == 0) {
    layout = photon_sort_emitter_layout(kg, batch->sort_narrow_tan, light_id, is_world, is_mesh);
  }
  batch->sort_keys[photon_gpu_batch_path(emit, photon_index)] = photon_sort_key(
      emit, layout, light_index, P, D);
}

/* Store photon k of photon path `photon_index` of the pass `emit`, keyed by its batch path
 * (KernelPhotonBatch). The power's stochastic rounding is seeded by the pass, the path and k. */
ccl_device_inline void photon_gpu_store_record(const uint batch_path,
                                               const int k,
                                               const ccl_private KernelPhotonGPU &record)
{
  ccl_global KernelPhotonBatch *batch = photon_gpu_batch();
  const uint o = atomic_fetch_and_add_uint32(&batch->counters[PHOTON_GPU_COUNTER_STORED], 1);
  if (o < batch->capacity) {
    batch->photons[o] = record;
    batch->keys[o] = batch_path * PHOTON_GPU_KEY_STRIDE + uint(k);
  }
}

#  ifdef __PHOTON_SPLIT__
/* M3.13.T3-D: measure s before packing and before the split. Prefix records still
 * consume the child's cap, but only its parent writes them. */
ccl_device_inline bool photon_split_store(PhotonSplitPath *split,
                                          KernelPhoton &photon,
                                          const int k)
{
  if (split->child >= 0) {
    photon.power = float3(photon.power) * split->scale;
    /* B9 R-1: reject a bad prefix before reserving a surface or volume record. */
    return !split->mismatch && split->records_before == split->skip && k >= split->skip;
  }
  if (split->event) {
    const float3 p = float3(photon.power);
    split->stored += 0.2126f * p.x + 0.7152f * p.y + 0.0722f * p.z;
  }
  return true;
}
#  endif

ccl_device_inline void photon_gpu_store(const ccl_private KernelPhotonEmit *emit,
                                        const uint photon_index,
                                        const int k,
                                        const ccl_private KernelPhoton &photon)
{
  photon_gpu_store_record(
      photon_gpu_batch_path(emit, photon_index),
      k,
      photon_record_encode(photon, hash_uint3(photon_index, uint(k), emit->seed ^ 0x5bd1e995u)));
}

/* Store volume photon k as photon_gpu_store() does, with the scattering coefficient where it
 * scattered and the anisotropy of its one Henyey-Greenstein lobe there, if it was one
 * (photon_volume_record_encode(), photon_phases_g_bits()). */
ccl_device_inline void photon_gpu_store_volume(const ccl_private KernelPhotonEmit *emit,
                                               const uint photon_index,
                                               const int k,
                                               const ccl_private KernelPhoton &photon,
                                               const Spectrum sigma_s,
                                               const uint g_bits)
{
  photon_gpu_store_record(
      photon_gpu_batch_path(emit, photon_index),
      k,
      photon_volume_record_encode(photon,
                                  spectrum_to_rgb(sigma_s),
                                  g_bits,
                                  hash_uint3(photon_index, uint(k), emit->seed ^ 0x5bd1e995u)));
}
#else
#  define photon_surface_shader_eval surface_shader_eval
#  define photon_volume_shader_eval volume_shader_eval
#  define photon_light_sample_shader_eval_forward light_sample_shader_eval_forward
#endif

/* Share of a mesh emitter's photons that pick their triangle uniformly instead of by the
 * emitter's CDF (photon_emit_mesh_light()). */
#define PHOTON_MESH_TRIANGLE_UNIFORM 0.1f

/* Share of the world's photons that take a direction uniform on the sphere instead of one from
 * the background light's importance sampling (photon_world_direction_sample()). */
#define PHOTON_WORLD_UNIFORM 0.1f

/* Random number dimensions of a photon path. Photon i of a pass is sample i of an Owen-scrambled
 * Sobol sequence seeded by the pass, so the photons of one pass are stratified. */
enum PhotonRandomDimension {
  PHOTON_RNG_LIGHT = 0,
  PHOTON_RNG_POSITION = 1,
  PHOTON_RNG_DIRECTION = 2,
  PHOTON_RNG_WAVELENGTH = 3,
  PHOTON_RNG_BOUNCE_BASE = 4,

  /* Per bounce, added to PHOTON_RNG_BOUNCE_BASE + bounce * PHOTON_RNG_BOUNCE_NUM. */
  PHOTON_RNG_BSDF = 0,
  PHOTON_RNG_TERMINATE = 1,
  PHOTON_RNG_BOUNCE_NUM = 2,

  /* Whether to aim at the casters, and which one (photon_emit_direction_aimed()), after every
   * bounce's dimensions. Drawn only if the scene has casters. */
  PHOTON_RNG_AIM = PHOTON_RNG_BOUNCE_BASE + PHOTON_MAX_PATH_STEPS * PHOTON_RNG_BOUNCE_NUM,

  /* Per step, added to PHOTON_RNG_PASS_BASE + step: whether the photon passes a surface that some
   * camera rays don't see (object ray visibility, see the top). Drawn only at such surfaces, so a
   * scene where every object is visible to every ray draws none. */
  PHOTON_RNG_PASS_BASE = PHOTON_RNG_AIM + 1,

  /* Which triangle of a mesh emitter (photon_emit_mesh_light()), after every step's dimension.
   * Drawn only by photons of mesh emitters. */
  PHOTON_RNG_TRIANGLE = PHOTON_RNG_PASS_BASE + PHOTON_MAX_PATH_STEPS,

  /* The photon's time and, with rolling shutter, the image row it stands for
   * (photon_time_sample()). Drawn only with motion blur on. */
  PHOTON_RNG_TIME = PHOTON_RNG_TRIANGLE + 1,

  /* Per step, added to PHOTON_RNG_VOLUME_BASE + step, 4D: the scatter distance, the color channel
   * it is sampled for and the phase function's direction (photon_volume_sample()). Drawn only on
   * segments through a homogeneous scattering volume with Volume Caustics on. */
  PHOTON_RNG_VOLUME_BASE = PHOTON_RNG_TIME + 1,
};

/* The entry of a CDF of num + 1 values from 0 to 1 that rand falls in: the first i with
 * rand < cdf[i + 1], or the last entry. Its probability is cdf[i + 1] - cdf[i]. */
ccl_device_inline int photon_cdf_pick(const float *cdf, const int num, const float rand)
{
  int low = 0;
  int high = num - 1;
  while (low < high) {
    const int mid = (low + high) >> 1;
    if (rand < cdf[mid + 1]) {
      high = mid;
    }
    else {
      low = mid + 1;
    }
  }
  return low;
}

ccl_device_inline float photon_rng_1D(const ccl_private KernelPhotonEmit *emit,
                                      const uint index,
                                      const uint dimension)
{
  return sobol_burley_sample_1D(index, dimension, emit->seed, 0xffffffff);
}

ccl_device_inline float2 photon_rng_2D(const ccl_private KernelPhotonEmit *emit,
                                       const uint index,
                                       const uint dimension)
{
  return sobol_burley_sample_2D(index, dimension, emit->seed, 0xffffffff);
}

ccl_device_inline float3 photon_rng_3D(const ccl_private KernelPhotonEmit *emit,
                                       const uint index,
                                       const uint dimension)
{
  return sobol_burley_sample_3D(index, dimension, emit->seed, 0xffffffff);
}

ccl_device_inline uint photon_rng_bounce(const int bounce, const uint dimension)
{
  return PHOTON_RNG_BOUNCE_BASE + uint(bounce) * PHOTON_RNG_BOUNCE_NUM + dimension;
}

/* The photon's time (decision D42): with motion blur on, drawn once from the camera's shutter
 * distribution, the table camera_sample() reads, and with rolling shutter for a row picked
 * uniformly, by camera_sample()'s formula: over all photons, the frame's mix of times. Without
 * motion blur 0.5, as for camera rays. In frames with time slabs (decision D94 D) the pass's
 * photons draw it inside the pass's slab of the shutter. */
ccl_device_inline float photon_time_sample(KernelGlobals kg,
                                           const ccl_private KernelPhotonEmit *emit,
                                           const uint photon_index)
{
  if (kernel_data.cam.shuttertime == -1.0f) {
    return 0.5f;
  }
  const float2 rand = photon_rng_2D(emit, photon_index, PHOTON_RNG_TIME);
  /* Time slabs (M3.6.T3 item 7, photon_time_slab_of_index()): inside the pass's slab of the
   * shutter, which the camera samples that gather this pass's map share. */
  const float rand_time = (emit->time_slab_width > 0.0f) ?
                              photon_time_slab_rand(
                                  emit->time_slab_start, emit->time_slab_width, rand.x) :
                              rand.x;
  float time = lookup_table_read(
      kg, rand_time, kernel_data.cam.shutter_table_offset, SHUTTER_TABLE_SIZE);
  if (kernel_data.cam.rolling_shutter_type) {
    const int height = kernel_data.cam.height;
    const int y = min(int(rand.y * float(height)), height - 1);
    const float row_time = 1.0f - float(y) / height;
    const float duration = kernel_data.cam.rolling_shutter_duration;
    if (duration != 0.0f) {
      time = (time - 0.5f) * duration + (row_time - 0.5f) * (1.0f - duration) + 0.5f;
    }
    else {
      time = row_time;
    }
  }
  return time;
}

ccl_device_inline void photon_emit_ray(ccl_private Ray *ray,
                                       const float3 P,
                                       const float3 D,
                                       const float time)
{
  ray->P = P;
  ray->D = D;
  ray->tmin = 0.0f;
  ray->tmax = FLT_MAX;
  ray->time = time;
#ifdef __RAY_DIFFERENTIALS__
  ray->dP = differential_zero_compact();
  ray->dD = differential_zero_compact();
#endif
  ray->self.object = OBJECT_NONE;
  ray->self.prim = PRIM_NONE;
  ray->self.light_object = OBJECT_NONE;
  ray->self.light_prim = PRIM_NONE;
}

/* An intersection with light `light_id` at distance t, for the light evaluation functions. */
ccl_device_inline Intersection photon_light_isect(const int light_id,
                                                  const int object,
                                                  const float t)
{
  Intersection isect ccl_optional_struct_init;
  isect.t = t;
  isect.u = 0.0f;
  isect.v = 0.0f;
  isect.prim = light_id;
  isect.object = object;
  isect.type = PRIMITIVE_LAMP;
  return isect;
}

/* The light a photon path starts from: a light, or an emissive triangle of a mesh emitter. */
struct PhotonLight {
  /* Index in the kernel's light array; LAMP_NONE for a mesh emitter, and for the world unless it
   * has a background light. */
  int id;
  /* KernelLight::photon_shader_id: SHADER_USE_MIS, SHADER_CAST_SHADOW and the light's ray
   * visibility (SHADER_EXCLUDE_*). For a mesh emitter the same flags as light sampling gives its
   * triangles (light_sample(), triangle_light_sample()): its object's ray visibility, and
   * SHADER_USE_MIS only if light sampling serves the side the photon leaves from (Emission
   * Sampling). */
  int shader_flags;
  /* A mesh emitter: the photon leaves triangle `prim` of `object` at (u, v). Camera paths get its
   * light by BSDF-sampled rays of the kinds that see the object, and by light sampling only with
   * SHADER_USE_MIS. */
  bool is_mesh;
  int prim;
  float u;
  float v;
  /* A mesh emitter: the photon leaves on the back of its triangle, the side of the volume if the
   * emitter's material has one. */
  bool leaves_back;
  /* The world (photon_emit_world()): `id` is its background light, or LAMP_NONE if it has none.
   * Camera paths get its light by BSDF-sampled rays that leave the scene, if the world is visible
   * to their ray type, and by light sampling only with SHADER_USE_MIS. */
  bool is_world;
  /* A point or spot light of radius 0, a sun of angle 0, or a collimated area light (Spread below
   * PHOTON_SPREAD_COLLIMATED): camera paths reach it by light sampling only. */
  bool is_delta;
  /* A sun: camera paths see it at distance FLT_MAX. */
  bool is_distant;
  /* B13 item 5: P temporarily holds the near start until the skipped segment is checked. */
  bool precise_start;
  /* A point or spot light with Soft Falloff (see photon_emit_point_light()). */
  bool soft_falloff;
  /* The light's shader isn't constant, so it can depend on the distance from which camera paths
   * see the light (Light Falloff, Light Path's Ray Length): photon_light_connect() evaluates it
   * at the photon's first scattering vertex, and the photon's power at emission leaves it out. */
  bool shader_at_vertex;
  /* The light's object, for light and shadow linking; the mesh emitter's object. */
  int object;
  /* The light has shadow linking: camera paths reach it by a BSDF-sampled ray through a dedicated
   * shadow ray (photon_light_segment_kinds_seeing()). */
  bool shadow_linked;
  /* The photon passed a ray portal before its first scattering vertex. A camera path there
   * reaches the light through the portal only by a BSDF-sampled ray, and a ray that comes out of
   * a portal hits a light with weight one (PATH_RAY_MIS_SKIP, path_state_next()). */
  bool via_portal;
  /* Probability that the photon aims at the casters (KernelPhotonEmit::light_aim_probability);
   * zero without casters, and for a light that can't reach any. */
  float aim_probability;
  /* Start and direction of the photon's first segment. */
  float3 P;
  float3 D;
  /* The photon's time in the shutter, for every ray, shading and emission (decision D42). */
  float time;
#ifdef __PHOTON_GUIDE__
  /* Guiding (photon_caustics_types.h): the path's emitter among the emission's guided ones, -1 if
   * its paths aren't counted, and the word its photons carry, set where the path leaves its
   * light. */
  int guide_emitter;
  uint guide_word;
#  ifdef __KERNEL_GPU__
  /* The thread that traces the path (its launch index), for the word's place in the batch
   * (photon_guide_gpu_word_store()). Carried here and never read from OptiX below the ray
   * generation program: OptiX inlines a function that calls one of its device functions into the
   * entry program, with every function on the way to it, and their frames then belong to the
   * program for the whole launch. */
  uint guide_thread;
#  endif
#endif
#ifdef __PHOTON_SPLIT__
  /* M3.13.T3-D: how the emission measured the start (PhotonSplitMode), the start's density in
   * that measure, its unaimed part (1 - a) p_own, the sum of the aim domains' measures, and the
   * cones' growth or a narrow area light's tan(Spread / 2) (photon_split_rho()). */
  int split_mode;
  float split_pdf;
  float split_own;
  float split_total;
  float split_grow;
#endif
};

#ifdef __PHOTON_SPLIT__
ccl_device_inline void photon_split_note_start(ccl_private PhotonLight *light,
                                               const int mode,
                                               const float pdf,
                                               const float own,
                                               const float total,
                                               const float grow)
{
  light->split_mode = mode;
  light->split_pdf = pdf;
  light->split_own = own;
  light->split_total = total;
  light->split_grow = grow;
}
#endif

/* The light's shader in the photon's power at emission, for a photon leaving P along D: a constant
 * shader (the light's strength times its constant emission), which is the same from every vertex,
 * or one if photon_light_connect() evaluates it. */
ccl_device_inline bool photon_emit_shader_eval(KernelGlobals kg,
                                               IntegratorState state,
                                               const ccl_private PhotonLight *light,
                                               const float3 P,
                                               const float3 D,
                                               const float time,
                                               ccl_private Spectrum *emission)
{
  if (light->shader_at_vertex) {
    *emission = one_spectrum();
    return true;
  }
  return photon_light_sample_shader_eval_forward(
             kg, state, light->id, P + D, -D, 1.0f, time, *emission) == SHADER_EVAL_OK;
}

/* Caster aiming (decisions D22, D25). With casters in the scene, a photon aims at them with
 * probability a (per light, KernelPhotonEmit::light_aim_probability; zero for a light that can't
 * reach any caster, which then emits as without casters) and otherwise samples its light as
 * without casters. Aiming picks a caster's bounding sphere with probability proportional to the
 * solid angle Omega_k of the cone it fills seen from the light, then a direction uniform in that
 * cone. The photon's weight divides by the density of the mixture, in the same measure as the
 * light's own:
 *
 *   pdf(D) = (1 - a) pdf_light(D) + a N(D) / sum_k Omega_k,
 *
 * N(D) being the number of cones that contain D (all of them for a sphere around the light). With
 * a < 1 every direction the light's own sampling can give keeps a non-zero density, so caustics of
 * surfaces that aren't ticked stay correct, only noisier; a direction the light can't emit in gets
 * zero weight from the light's evaluation, as without aiming. With a < 1 a sphere around the
 * emission point (a ticked floor or room around the light) is left out of the mixture: aiming at
 * it would only spread photons over every direction. If no sphere is left, the photon samples
 * its light alone, with the density pdf_light. Sun lights aim with their start point instead
 * (photon_sun_start_aimed()). */

/* The cone of directions from P that meet caster k's bounding sphere grown by `grow`. A photon
 * computes the cones of all casters once (photon_aim_cones()), for sampling and for the density.
 * A cone with no solid angle is neither sampled nor counted. */
struct PhotonAimCone {
  float3 axis;
  /* Cosine of the half angle, -1 if P lies inside the sphere (every direction). */
  float cos_angle;
  /* Squared sine of the half angle. */
  float sin_angle_sq;
  float one_minus_cos_angle;
  float solid_angle;
};

/* Whether the cone contains the unit direction D. Tested with the sine: the cosine of a small
 * angle rounds to 1, so for a caster that looks tiny from the light (under about a thousandth of
 * a radian) a cosine test would miss directions inside the cone, and a photon that the light's
 * own sampling sent there would get too small a density. */
ccl_device_inline bool photon_aim_cone_contains(const ccl_private PhotonAimCone *cone,
                                                const float3 D)
{
  if (cone->cos_angle <= -1.0f) {
    return true;
  }
  return dot(D, cone->axis) > 0.0f && len_squared(cross(D, cone->axis)) <= cone->sin_angle_sq;
}

ccl_device_inline PhotonAimCone photon_aim_cone(const ccl_private KernelPhotonEmit *emit,
                                                const int k,
                                                const float3 P,
                                                const float grow,
                                                const bool skip_inside)
{
  PhotonAimCone cone;
  const float3 to_center = float3(emit->casters[k].center) - P;
  const float dist_sq = len_squared(to_center);
  const float radius = emit->casters[k].radius + grow;
  if (!(dist_sq > sqr(radius))) {
    cone.axis = make_float3(0.0f, 0.0f, 1.0f);
    cone.cos_angle = -1.0f;
    cone.sin_angle_sq = 0.0f;
    cone.one_minus_cos_angle = 2.0f;
    cone.solid_angle = skip_inside ? 0.0f : 4.0f * M_PI_F;
    return cone;
  }
  const float sin_sq = sqr(radius) / dist_sq;
  cone.axis = to_center / sqrtf(dist_sq);
  cone.cos_angle = safe_sqrtf(1.0f - sin_sq);
  cone.sin_angle_sq = sin_sq;
  /* 1 - cos without cancellation for small cones. */
  cone.one_minus_cos_angle = sin_sq / (1.0f + cone.cos_angle);
  cone.solid_angle = M_2PI_F * cone.one_minus_cos_angle;
  return cone;
}

/* The cones of all casters from P, computed once per photon, without the spheres around P if
 * skip_inside. Returns the sum of their solid angles. */
ccl_device_inline float photon_aim_cones(const ccl_private KernelPhotonEmit *emit,
                                         const float3 P,
                                         const float grow,
                                         const bool skip_inside,
                                         ccl_private PhotonAimCone *cones)
{
  float total = 0.0f;
  for (int k = 0; k < emit->num_casters; k++) {
    cones[k] = photon_aim_cone(emit, k, P, grow, skip_inside);
    total += cones[k].solid_angle;
  }
  return total;
}

/* Sample a direction toward the casters from their cones, whose solid angles sum to `total`.
 * Returns false if no cone has a solid angle. */
ccl_device bool photon_aim_sample(const ccl_private KernelPhotonEmit *emit,
                                  const ccl_private PhotonAimCone *cones,
                                  const float total,
                                  const float rand_pick,
                                  const float2 rand_direction,
                                  ccl_private float3 *D,
                                  ccl_private int *picked)
{
  if (!(total > 0.0f)) {
    return false;
  }

  /* The cone where the cumulative solid angle passes rand_pick * total, or the last one with a
   * solid angle if rounding leaves the target at the end. */
  const float target = rand_pick * total;
  float sum = 0.0f;
  int pick = -1;
  for (int k = 0; k < emit->num_casters; k++) {
    const float solid_angle = cones[k].solid_angle;
    if (solid_angle > 0.0f) {
      pick = k;
      sum += solid_angle;
      if (target < sum) {
        break;
      }
    }
  }

  const PhotonAimCone cone = cones[pick];
  if (cone.cos_angle <= -1.0f) {
    *D = sample_uniform_sphere(rand_direction);
  }
  else {
    float cos_theta;
    float pdf;
    *D = sample_uniform_cone(
        cone.axis, cone.one_minus_cos_angle, rand_direction, &cos_theta, &pdf);
  }
  *picked = pick;
  return true;
}

/* Density in solid angle of photon_aim_sample() at D: the number of cones that contain D over the
 * sum of their solid angles. The cone D was sampled from (`picked`, or -1) counts whatever
 * rounding says, so an aimed photon never gets a zero density. */
ccl_device float photon_aim_pdf(const ccl_private KernelPhotonEmit *emit,
                                const ccl_private PhotonAimCone *cones,
                                const float total,
                                const float3 D,
                                const int picked)
{
  int count = 0;
  for (int k = 0; k < emit->num_casters; k++) {
    if (cones[k].solid_angle > 0.0f && (k == picked || photon_aim_cone_contains(&cones[k], D))) {
      count++;
    }
  }
  return (total > 0.0f) ? float(count) / total : 0.0f;
}

/* Area light Spread (stock: area_light_spread_attenuation(), Light::copy_to_kernel()'s
 * tan_half_spread and normalize_spread): the radiance toward D is the light's at full spread times
 * max((T - tan theta) normalize_spread, 0), theta being D's angle to the light's normal and
 * T = tan(Spread / 2). The light emits only inside the cone of half angle Spread / 2, and with
 * Spread 0 it is a beam along its normal, which light sampling treats as a delta (area_light_eval()
 * with tan_half_spread 0: the closest point of the light, attenuation pi, pdf 1). Photons sample
 * their direction inside the cone with a density close to the radiance times the cosine, so that
 * their weights barely vary at any spread (sampling the hemisphere, nearly all of a narrow
 * spread's photons carried nothing and the rare others were fireflies):
 *
 * - T <= 1 (Spread up to 90 degrees): a point in the plane at unit distance along the normal, at
 *   radius t = tan theta with an area density proportional to T - t on the disk of radius T (radial
 *   CDF 3u^2 - 2u^3 in u = t / T, inverted in closed form). In solid angle
 *   pdf = 3 (T - t) (1 + t^2)^(3/2) / (pi T^3), so radiance * cos / pdf is proportional to
 *   1 / (1 + t^2)^2, within [1/4, 1].
 * - T > 1: cosine-weighted inside the cone, pdf = cos / (pi sin^2(Spread / 2)); the weight is
 *   proportional to T - tan theta.
 * - Spread 180 degrees: the cosine-weighted hemisphere (PHOTON_EMIT_COSINE), as before.
 * - Below PHOTON_SPREAD_COLLIMATED (Spread under about 0.01 degrees, where the beam spreads by less
 *   than 0.1 mm per metre): exactly along the normal, with the beam's flux, as light sampling gives
 *   a surface such a light lights (photon_emit_area_light_spread()). The spread's normalization
 *   keeps the light's flux at every spread, so the caustic's energy is continuous toward 0. */
#define PHOTON_SPREAD_COLLIMATED 1e-4f

ccl_device_inline float3 photon_spread_direction_sample(const float3 N,
                                                        const float T,
                                                        const float2 rand)
{
  float3 X;
  float3 Y;
  make_orthonormals(N, &X, &Y);
  const float phi = M_2PI_F * rand.y;
  const float3 radial = cosf(phi) * X + sinf(phi) * Y;
  if (T <= 1.0f) {
    const float u = saturatef(
        0.5f - sinf(asinf(clamp(1.0f - 2.0f * rand.x, -1.0f, 1.0f)) * (1.0f / 3.0f)));
    return normalize(N + radial * (T * u));
  }
  const float sin_sq = 1.0f / (1.0f + sqr(1.0f / T));
  const float s_sq = sin_sq * rand.x;
  return radial * sqrtf(s_sq) + N * safe_sqrtf(1.0f - s_sq);
}

ccl_device_inline float photon_spread_direction_pdf(const float3 N, const float T, const float3 D)
{
  if (!(dot(D, N) > 0.0f)) {
    return 0.0f;
  }
  /* tan theta as area_light_spread_attenuation() computes it, so that T - t is the radiance's. */
  const float t = tan_angle(D, N);
  if (!(t < T)) {
    return 0.0f;
  }
  if (T <= 1.0f) {
    const float s = 1.0f + sqr(t);
    return 3.0f * (T - t) * s * sqrtf(s) / (M_PI_F * T * T * T);
  }
  const float sin_sq = 1.0f / (1.0f + sqr(1.0f / T));
  return dot(D, N) * M_1_PI_F / sin_sq;
}

/* A light's own direction sampling: cosine-weighted about N (area lights), uniform on the sphere
 * (point lights), uniform in the cone of directions whose cosine to N is at least `cone` (spot
 * lights), cosine-weighted on both sides of the surface, |cos| / (2 pi) (emissive triangles, which
 * emit on both sides unless their shader says otherwise), or inside an area light's spread, `cone`
 * being the tangent of its half angle (photon_spread_direction_sample()). */
enum PhotonEmitDirection {
  PHOTON_EMIT_COSINE,
  PHOTON_EMIT_SPHERE,
  PHOTON_EMIT_CONE,
  PHOTON_EMIT_COSINE_TWO_SIDED,
  PHOTON_EMIT_SPREAD,
};

ccl_device_inline float3 photon_emit_direction_sample(const PhotonEmitDirection type,
                                                      const float3 N,
                                                      const float cos_cone,
                                                      const float2 rand)
{
  float pdf;
  float3 D;
  if (type == PHOTON_EMIT_COSINE) {
    sample_cos_hemisphere(N, rand, &D, &pdf);
  }
  else if (type == PHOTON_EMIT_SPHERE) {
    D = sample_uniform_sphere(rand);
  }
  else if (type == PHOTON_EMIT_SPREAD) {
    D = photon_spread_direction_sample(N, cos_cone, rand);
  }
  else if (type == PHOTON_EMIT_COSINE_TWO_SIDED) {
    /* A side, then cosine-weighted about that side's normal. */
    const bool back = (rand.x >= 0.5f);
    const float2 rand_side = make_float2(back ? 2.0f * rand.x - 1.0f : 2.0f * rand.x, rand.y);
    sample_cos_hemisphere(back ? -N : N, rand_side, &D, &pdf);
  }
  else {
    float cos_theta;
    D = sample_uniform_cone(N, 1.0f - cos_cone, rand, &cos_theta, &pdf);
  }
  return D;
}

ccl_device_inline float photon_emit_direction_pdf(const PhotonEmitDirection type,
                                                  const float3 N,
                                                  const float cos_cone,
                                                  const float3 D)
{
  if (type == PHOTON_EMIT_COSINE) {
    return fmaxf(dot(D, N), 0.0f) * M_1_PI_F;
  }
  if (type == PHOTON_EMIT_SPHERE) {
    return 0.25f * M_1_PI_F;
  }
  if (type == PHOTON_EMIT_COSINE_TWO_SIDED) {
    return fabsf(dot(D, N)) * M_1_2PI_F;
  }
  if (type == PHOTON_EMIT_SPREAD) {
    return photon_spread_direction_pdf(N, cos_cone, D);
  }
  const float one_minus_cos = 1.0f - cos_cone;
  return (one_minus_cos > 0.0f && dot(D, N) >= cos_cone) ? M_1_2PI_F / one_minus_cos : 0.0f;
}

/* B13 item 5: keep the original start for emission and for lines with an upstream
 * hit. Construct the same line again on a nearby plane before rounding the far
 * point. Use that plane for overlaps and Guiding too, so a small disk's cells
 * survive even when the scene radius is millions of times larger. */
template<bool extended>
ccl_device_inline float3 photon_sun_disk_point(const ccl_private KernelPhotonEmit *emit,
                                               ccl_private PhotonLight *light,
                                               const int k,
                                               const float3 offset,
                                               const float3 D,
                                               const float3 O)
{
  const float3 center = float3(emit->casters[k].center);
  const float r = emit->casters[k].radius;
  if (extended && (emit->precise_start[k / 32] & (1u << (k % 32)))) {
    light->precise_start = true;
    light->P = center - D * r + offset * r;
  }
  return center - D * dot(center - O, D) + offset * r;
}

#ifdef __PHOTON_GUIDE__
/* Guiding (photon_caustics_types.h). The point of the unit square that the concentric map
 * (sample_uniform_disk()) sends to the disk point of radius r in direction (x, y). */
ccl_device_inline float2 photon_guide_square_of_disk(const float x, const float y, const float r)
{
  float a;
  float b;
  if (fabsf(x) > fabsf(y)) {
    a = (x > 0.0f) ? r : -r;
    b = a * atanf(y / x) * (4.0f * M_1_PI_F);
  }
  else {
    b = (y > 0.0f) ? r : -r;
    a = b * atanf(x / y) * (4.0f * M_1_PI_F);
  }
  return make_float2(0.5f * a + 0.5f, 0.5f * b + 0.5f);
}

/* The point of the unit square that disk_light_sample() maps to (x, y) of the unit disk. */
ccl_device_inline float2 photon_guide_disk_uv(const float x, const float y)
{
  const float r2 = min(sqr(x) + sqr(y), 1.0f);
  if (!(r2 > 0.0f)) {
    return make_float2(0.5f, 0.5f);
  }
  return photon_guide_square_of_disk(x, y, sqrtf(r2));
}

/* The point of the unit square that sample_uniform_cone() maps to D, for a D inside the cone. */
ccl_device_inline float2 photon_guide_cone_uv(const ccl_private PhotonAimCone *cone,
                                              const float3 D)
{
  float3 T;
  float3 B;
  make_orthonormals(cone->axis, &T, &B);
  const float x = dot(D, T);
  const float y = dot(D, B);
  const float sin_sq = sqr(x) + sqr(y);
  if (!(sin_sq > 0.0f)) {
    return make_float2(0.5f, 0.5f);
  }
  /* The disk's squared radius is (1 - cos) / (1 - cos of the half angle). */
  const float r2 = min(sin_sq / ((1.0f + dot(D, cone->axis)) * cone->one_minus_cos_angle), 1.0f);
  return photon_guide_square_of_disk(x, y, sqrtf(r2));
}

#  ifdef __KERNEL_GPU__
/* The word of the path that thread `thread` traces, to the batch's array of them (one word a
 * batch path; null: the pass isn't counted). A key launch stores none.
 *
 * The thread is the caller's (PhotonLight::guide_thread), not optixGetLaunchIndex() here: with
 * that call the emission functions around this one, photon_emit_direction_aimed() and
 * photon_emit_area_light_spread() with their shader data, were inlined into the ray generation
 * program, whose direct stack grew from 288 bytes to 7 KB for every thread the device runs: 310 MB
 * of an RTX 4070 Ti's memory, and every later photon trace of the session 0.5 to 2 % slower in
 * the larger stack (M3.7.T3 run 23). */
ccl_device_inline void photon_guide_gpu_word_store(const uint thread, const uint word)
{
  ccl_global KernelPhotonBatch *batch = photon_gpu_batch();
  if (batch->guide_words == nullptr || batch->sort_keys != nullptr) {
    return;
  }
  const uint batch_path = (batch->perm != nullptr) ?
                              (thread & ~uint(PHOTON_GPU_SORT_CHUNK - 1)) + batch->perm[thread] :
                              thread;
  batch->guide_words[batch_path] = word;
}
#  endif

/* The path left through cell `cell` of caster `caster`'s aim domain: count it, and set the word
 * its photons carry; rho is the aimed part's share of the path's density. */
ccl_device_inline void photon_guide_path_inside(const ccl_private KernelPhotonEmit *emit,
                                                ccl_private PhotonLight *light,
                                                const int caster,
                                                const int cell,
                                                const float rho)
{
  light->guide_word = photon_guide_word(light->guide_emitter, caster, cell, rho);
#  ifdef __KERNEL_GPU__
  /* On the GPU a path's emission is sampled more than once (the key launch of the sorted trace,
   * a batch traced again), so nothing is counted here: the path's word goes to the batch
   * (KernelPhotonBatch::guide_words) and a kernel counts the words of the passes that are kept
   * (photon_guide_emitted). */
  photon_guide_gpu_word_store(light->guide_thread, light->guide_word);
#  else
#    ifdef __PHOTON_SPLIT__
  /* M3.13.T3-D review item 1: a child or verify replay repeats an emission already counted. */
  if (photon_split_path && photon_split_path->child >= 0) {
    return;
  }
#    endif
  atomic_fetch_and_inc_uint32(
      &emit->guide_emitted[(light->guide_emitter * emit->num_casters + caster) *
                               PHOTON_GUIDE_CELLS +
                           cell]);
#  endif
}

/* Whether a cone has a table: spheres around P stay untabled. */
ccl_device_inline bool photon_guide_cone_tabled(const ccl_private PhotonAimCone *cone)
{
  return cone->solid_angle > 0.0f && cone->cos_angle > -1.0f;
}

/* A path of an untrained emitter, sampled by the unguided code: its word, from the first tabled
 * cone that contains D (the cone D was sampled from counts whatever rounding says, as in
 * photon_aim_pdf()). Out of line on the CPU, so the unguided code around its call stays as it
 * was; inline on the GPU, where only the modules with Guiding hold it (ccl_photon_guide_helper). */
ccl_photon_guide_helper void photon_guide_cone_word(const ccl_private KernelPhotonEmit *emit,
                                                    ccl_private PhotonLight *light,
                                                    const ccl_private PhotonAimCone *cones,
                                                    const float total,
                                                    const float a,
                                                    const float3 D,
                                                    const float pdf,
                                                    const int picked)
{
  if (!(pdf > 0.0f)) {
    return;
  }
  for (int k = 0; k < emit->num_casters; k++) {
    if (!photon_guide_cone_tabled(&cones[k]) ||
        (k != picked && !photon_aim_cone_contains(&cones[k], D)))
    {
      continue;
    }
    const float pdf_aim = photon_aim_pdf(emit, cones, total, D, picked);
    photon_guide_path_inside(emit,
                             light,
                             k,
                             photon_guide_cell(photon_guide_cone_uv(&cones[k], D)),
                             a * pdf_aim / pdf);
    return;
  }
}

/* photon_emit_direction_aimed() for a trained emitter. The aimed share splits: guide_beta of it
 * samples the emitter's tables (a caster by its learned weight, then a cell of its table, uniform
 * in the cell), the rest aims as without tables. The density is the mixture's, exactly:
 *
 *   pdf(D) = (1 - a) pdf_light(D)
 *            + a [beta sum_k w_k g_k(D) / (W Omega_k) + (1 - beta) N(D) / sum_k Omega_k],
 *
 * the sums over the cones that contain D, g_k the table's density against uniform in D's cell, W
 * the sum of the weights of the tabled cones this photon has (beta is 0 where it has none). The
 * path's cell for the counters is the one of the first tabled cone that contains D. */
ccl_photon_guide_helper bool photon_guide_emit_direction(const ccl_private KernelPhotonEmit *emit,
                                                         ccl_private PhotonLight *light,
                                                         const ccl_private PhotonAimCone *cones,
                                                         const float total,
                                                         const float rand_aim,
                                                         const float a,
                                                         const PhotonEmitDirection type,
                                                         const float3 N,
                                                         const float cos_cone,
                                                         const float2 rand_direction,
                                                         ccl_private float3 *D,
                                                         ccl_private float *pdf)
{
  const ccl_global float *weight = emit->guide_weight + light->guide_emitter * emit->num_casters;
  const ccl_global KernelPhotonGuideTable *tables = emit->guide_tables +
                                                    light->guide_emitter * emit->num_casters;
  float total_weight = 0.0f;
  for (int k = 0; k < emit->num_casters; k++) {
    if (photon_guide_cone_tabled(&cones[k])) {
      total_weight += weight[k];
    }
  }
  const float beta = (total_weight > 0.0f) ? emit->guide_beta : 0.0f;
  int picked = -1;
  int learned = -1;
  int learned_cell = 0;
  if (rand_aim < a * beta) {
    const float target = rand_aim / (a * beta) * total_weight;
    float sum = 0.0f;
    for (int k = 0; k < emit->num_casters; k++) {
      if (photon_guide_cone_tabled(&cones[k]) && weight[k] > 0.0f) {
        learned = k;
        sum += weight[k];
        if (target < sum) {
          break;
        }
      }
    }
    float2 rand = rand_direction;
    learned_cell = photon_guide_table_sample(&tables[learned], &rand);
    float cos_theta;
    float pdf_cone;
    *D = sample_uniform_cone(
        cones[learned].axis, cones[learned].one_minus_cos_angle, rand, &cos_theta, &pdf_cone);
  }
  else if (rand_aim < a) {
    if (!photon_aim_sample(emit,
                           cones,
                           total,
                           (rand_aim - a * beta) / (a * (1.0f - beta)),
                           rand_direction,
                           D,
                           &picked))
    {
      return false;
    }
  }
  else {
    *D = photon_emit_direction_sample(type, N, cos_cone, rand_direction);
  }
  float pdf_learned = 0.0f;
  int cell_caster = -1;
  int cell = 0;
  for (int k = 0; k < emit->num_casters; k++) {
    if (!photon_guide_cone_tabled(&cones[k]) ||
        (k != learned && k != picked && !photon_aim_cone_contains(&cones[k], *D)))
    {
      continue;
    }
    const int c = (k == learned) ? learned_cell :
                                   photon_guide_cell(photon_guide_cone_uv(&cones[k], *D));
    if (cell_caster < 0) {
      cell_caster = k;
      cell = c;
    }
    pdf_learned += weight[k] * tables[k].density[c] / cones[k].solid_angle;
  }
  float pdf_aim = photon_aim_pdf(emit, cones, total, *D, picked);
  if (beta > 0.0f) {
    pdf_aim = beta * pdf_learned / total_weight + (1.0f - beta) * pdf_aim;
  }
  *pdf = (1.0f - a) * photon_emit_direction_pdf(type, N, cos_cone, *D) + a * pdf_aim;
  if (!(*pdf > 0.0f)) {
    return false;
  }
  if (cell_caster >= 0) {
    photon_guide_path_inside(emit, light, cell_caster, cell, a * pdf_aim / *pdf);
  }
  return true;
}

/* photon_guide_cone_word() for a sun (and the world): the first caster disk that contains P. */
ccl_photon_guide_helper void photon_guide_sun_word(const ccl_private KernelPhotonEmit *emit,
                                                   ccl_private PhotonLight *light,
                                                   const float a,
                                                   const float3 D,
                                                   const float3 O,
                                                   const float3 P,
                                                   const int picked,
                                                   const float total,
                                                   const float pdf)
{
  if (!(pdf > 0.0f)) {
    return;
  }
  int count = 0;
  int cell_caster = -1;
  int cell = 0;
  float3 ru;
  float3 rv;
  make_orthonormals(D, &ru, &rv);
  for (int k = 0; k < emit->num_casters; k++) {
    const float r = emit->casters[k].radius;
    const float3 center = float3(emit->casters[k].center);
    const float3 d = P - (center - D * dot(center - O, D));
    if (!(k == picked || len_squared(d) <= sqr(r))) {
      continue;
    }
    count++;
    if (cell_caster < 0 && r > 0.0f) {
      cell_caster = k;
      cell = photon_guide_cell(photon_guide_disk_uv(dot(d, ru) / r, dot(d, rv) / r));
    }
  }
  if (cell_caster >= 0) {
    photon_guide_path_inside(
        emit, light, cell_caster, cell, a * (float(count) / (M_PI_F * total)) / pdf);
  }
}

/* photon_sun_start_aimed() for a trained sun, as photon_guide_emit_direction() for a cone: a
 * caster's table lies over the unit square that disk_light_sample() maps to its disk. The density
 * in area on the plane:
 *
 *   pdf(x) = (1 - a) [x in the scene's disk] / (pi R^2)
 *            + a [beta sum_k w_k g_k(x) / (W pi r_k^2) + (1 - beta) N(x) / sum_k (pi r_k^2)],
 *
 * the sums over the disks that contain x. */
template<bool extended>
ccl_photon_guide_helper bool photon_guide_sun_start(const ccl_private KernelPhotonEmit *emit,
                                                    ccl_private PhotonLight *light,
                                                    const uint photon_index,
                                                    const float a,
                                                    const float3 D,
                                                    const float2 rand_position,
                                                    const float total,
                                                    ccl_private float3 *P,
                                                    ccl_private float *pdf_area)
{
  const float radius = emit->bounds_radius;
  const float3 O = float3(emit->bounds_center) - D * radius;
  const ccl_global float *weight = emit->guide_weight + light->guide_emitter * emit->num_casters;
  const ccl_global KernelPhotonGuideTable *tables = emit->guide_tables +
                                                    light->guide_emitter * emit->num_casters;
  float total_weight = 0.0f;
  for (int k = 0; k < emit->num_casters; k++) {
    if (emit->casters[k].radius > 0.0f) {
      total_weight += weight[k];
    }
  }
  const float beta = (total_weight > 0.0f) ? emit->guide_beta : 0.0f;
  float3 ru;
  float3 rv;
  make_orthonormals(D, &ru, &rv);
  const float rand_aim = photon_rng_1D(emit, photon_index, PHOTON_RNG_AIM);
  int picked = -1;
  int learned = -1;
  int learned_cell = 0;
  if (rand_aim < a * beta) {
    const float target = rand_aim / (a * beta) * total_weight;
    float sum = 0.0f;
    for (int k = 0; k < emit->num_casters; k++) {
      if (emit->casters[k].radius > 0.0f && weight[k] > 0.0f) {
        learned = k;
        sum += weight[k];
        if (target < sum) {
          break;
        }
      }
    }
    float2 rand = rand_position;
    learned_cell = photon_guide_table_sample(&tables[learned], &rand);
    *P = photon_sun_disk_point<extended>(emit, light, learned, disk_light_sample(D, rand), D, O);
  }
  else if (rand_aim < a) {
    const float3 offset = disk_light_sample(D, rand_position);
    const float target = (rand_aim - a * beta) / (a * (1.0f - beta)) * total;
    float sum = 0.0f;
    for (picked = 0; picked < emit->num_casters - 1; picked++) {
      sum += sqr(emit->casters[picked].radius);
      if (target < sum) {
        break;
      }
    }
    *P = photon_sun_disk_point<extended>(emit, light, picked, offset, D, O);
  }
  else {
    *P = O + disk_light_sample(D, rand_position) * radius;
  }

  float pdf = 0.0f;
  if ((picked == -1 && learned == -1) || len_squared(*P - O) <= sqr(radius)) {
    pdf += (1.0f - a) / (M_PI_F * sqr(radius));
  }
  const float3 point = extended && light->precise_start ? light->P : *P;
  const float3 plane = extended && light->precise_start ? point : O;
  int count = 0;
  float pdf_learned = 0.0f;
  int cell_caster = -1;
  int cell = 0;
  for (int k = 0; k < emit->num_casters; k++) {
    const float r = emit->casters[k].radius;
    const float3 center = float3(emit->casters[k].center);
    const float3 d = point - (center - D * dot(center - plane, D));
    if (!(k == picked || k == learned || len_squared(d) <= sqr(r))) {
      continue;
    }
    count++;
    if (!(r > 0.0f)) {
      continue;
    }
    const int c = (k == learned) ?
                      learned_cell :
                      photon_guide_cell(photon_guide_disk_uv(dot(d, ru) / r, dot(d, rv) / r));
    if (cell_caster < 0) {
      cell_caster = k;
      cell = c;
    }
    pdf_learned += weight[k] * tables[k].density[c] / (M_PI_F * sqr(r));
  }
  float pdf_aim = float(count) / (M_PI_F * total);
  if (beta > 0.0f) {
    pdf_aim = beta * pdf_learned / total_weight + (1.0f - beta) * pdf_aim;
  }
  pdf += a * pdf_aim;
  *pdf_area = pdf;
  if (!(pdf > 0.0f)) {
    return false;
  }
  if (cell_caster >= 0) {
    photon_guide_path_inside(emit, light, cell_caster, cell, a * pdf_aim / pdf);
  }
  return true;
}
#endif /* __PHOTON_GUIDE__ */

/* Sample a photon's direction from P with the aiming mixture (see above), aiming with probability
 * a, and return its density in solid angle. Only called if a > 0. */
ccl_device bool photon_emit_direction_aimed(const ccl_private KernelPhotonEmit *emit,
                                            const uint photon_index,
                                            const float a,
                                            const float3 P,
                                            const float grow,
                                            const PhotonEmitDirection type,
                                            const float3 N,
                                            const float cos_cone,
                                            const float2 rand_direction,
                                            ccl_private float3 *D,
                                            ccl_private float *pdf,
                                            ccl_private PhotonLight *light)
{
  PhotonAimCone cones[PHOTON_MAX_CASTERS];
  const float total = photon_aim_cones(emit, P, grow, a < 1.0f, cones);
  if (a < 1.0f && total == 0.0f) {
    /* Every caster's sphere contains P: the light's own sampling alone. */
    *D = photon_emit_direction_sample(type, N, cos_cone, rand_direction);
    *pdf = photon_emit_direction_pdf(type, N, cos_cone, *D);
    return *pdf > 0.0f;
  }

  const float rand_aim = photon_rng_1D(emit, photon_index, PHOTON_RNG_AIM);
#ifdef __PHOTON_GUIDE__
  if (light->guide_emitter >= 0 && emit->guide_trained[light->guide_emitter]) {
#  ifdef __PHOTON_SPLIT__
    const bool guided = photon_guide_emit_direction(
        emit, light, cones, total, rand_aim, a, type, N, cos_cone, rand_direction, D, pdf);
    photon_split_note_start(light,
                            PHOTON_SPLIT_MODE_CONE,
                            *pdf,
                            (1.0f - a) * photon_emit_direction_pdf(type, N, cos_cone, *D),
                            total,
                            grow);
    return guided;
#  else
    return photon_guide_emit_direction(
        emit, light, cones, total, rand_aim, a, type, N, cos_cone, rand_direction, D, pdf);
#  endif
  }
#endif
  int picked = -1;
  if (rand_aim < a) {
    if (!photon_aim_sample(emit, cones, total, rand_aim / a, rand_direction, D, &picked)) {
      return false;
    }
  }
  else {
    *D = photon_emit_direction_sample(type, N, cos_cone, rand_direction);
  }
  *pdf = (1.0f - a) * photon_emit_direction_pdf(type, N, cos_cone, *D) +
         a * photon_aim_pdf(emit, cones, total, *D, picked);
#ifdef __PHOTON_GUIDE__
  if (light->guide_emitter >= 0) {
    photon_guide_cone_word(emit, light, cones, total, a, *D, *pdf, picked);
  }
#endif
#ifdef __PHOTON_SPLIT__
  photon_split_note_start(light,
                          PHOTON_SPLIT_MODE_CONE,
                          *pdf,
                          (1.0f - a) * photon_emit_direction_pdf(type, N, cos_cone, *D),
                          total,
                          grow);
#endif
  return *pdf > 0.0f;
}

/* Start point of a sun's photon traveling along D, with casters (a > 0): on the plane through O
 * perpendicular to D, O lying outside the scene's bounding sphere (radius R) as without casters.
 * With probability a the point lies on a caster's disk, its bounding sphere projected onto the
 * plane along D, picked in proportion to its area; otherwise on the scene's disk, as without
 * casters. Every line along D that meets a caster crosses its disk. The density in area on the
 * plane:
 *
 *   pdf(x) = (1 - a) [x in the scene's disk] / (pi R^2) + a N(x) / sum_k (pi r_k^2),
 *
 * N(x) being the number of caster disks that contain x. */
template<bool extended>
ccl_device bool photon_sun_start_aimed(const ccl_private KernelPhotonEmit *emit,
                                       const uint photon_index,
                                       const float a,
                                       const float3 D,
                                       const float2 rand_position,
                                       ccl_private float3 *P,
                                       ccl_private float *pdf_area,
                                       ccl_private PhotonLight *light)
{
  const float radius = emit->bounds_radius;
  const float3 O = float3(emit->bounds_center) - D * radius;
  if constexpr (extended) {
    light->precise_start = false;
#ifdef __KERNEL_OPTIX__
    /* B13 item 5: keep the original rounding of the start and its density for
     * ordinary scenes. A small difference can change the next Guiding table.
     * Specialize only the disk calculation to keep the trace's stack small. */
    static_assert(PHOTON_MAX_CASTERS == 64);
    if (!(emit->precise_start[0] || emit->precise_start[1])) {
      return photon_sun_start_aimed<false>(
          emit, photon_index, a, D, rand_position, P, pdf_area, light);
    }
#endif
  }

  float total = 0.0f;
  for (int k = 0; k < emit->num_casters; k++) {
    total += sqr(emit->casters[k].radius);
  }
  if (!(total > 0.0f)) {
    return false;
  }
#ifdef __PHOTON_GUIDE__
  if (light->guide_emitter >= 0 && emit->guide_trained[light->guide_emitter]) {
#  ifdef __PHOTON_SPLIT__
    const bool guided = photon_guide_sun_start<extended>(
        emit, light, photon_index, a, D, rand_position, total, P, pdf_area);
    photon_split_note_start(light,
                            PHOTON_SPLIT_MODE_DISK,
                            *pdf_area,
                            (1.0f - a) / (M_PI_F * sqr(radius)),
                            M_PI_F * total,
                            0.0f);
    return guided;
#  else
    return photon_guide_sun_start<extended>(
        emit, light, photon_index, a, D, rand_position, total, P, pdf_area);
#  endif
  }
#endif

  /* A point in the unit disk perpendicular to D. */
  const float3 offset = disk_light_sample(D, rand_position);
  const float rand_aim = photon_rng_1D(emit, photon_index, PHOTON_RNG_AIM);
  int picked = -1;
  if (rand_aim < a) {
    const float target = rand_aim / a * total;
    float sum = 0.0f;
    for (picked = 0; picked < emit->num_casters - 1; picked++) {
      sum += sqr(emit->casters[picked].radius);
      if (target < sum) {
        break;
      }
    }
    *P = photon_sun_disk_point<extended>(emit, light, picked, offset, D, O);
  }
  else {
    *P = O + offset * radius;
  }

  float pdf = 0.0f;
  if (picked == -1 || len_squared(*P - O) <= sqr(radius)) {
    pdf += (1.0f - a) / (M_PI_F * sqr(radius));
  }
  const float3 point = extended && light->precise_start ? light->P : *P;
  const float3 plane = extended && light->precise_start ? point : O;
  int count = 0;
  for (int k = 0; k < emit->num_casters; k++) {
    const float3 center = float3(emit->casters[k].center);
    const float3 disk_center = center - D * dot(center - plane, D);
    if (k == picked || len_squared(point - disk_center) <= sqr(emit->casters[k].radius)) {
      count++;
    }
  }
  pdf += a * float(count) / (M_PI_F * total);
  *pdf_area = pdf;
#ifdef __PHOTON_GUIDE__
  if (light->guide_emitter >= 0) {
    photon_guide_sun_word(emit, light, a, D, plane, point, picked, total, pdf);
  }
#endif
#ifdef __PHOTON_SPLIT__
  photon_split_note_start(light,
                          PHOTON_SPLIT_MODE_DISK,
                          pdf,
                          (1.0f - a) / (M_PI_F * sqr(radius)),
                          M_PI_F * total,
                          0.0f);
#endif
  return pdf > 0.0f;
}

/* Aiming by position, for an area light whose spread cone is narrower than the casters look from
 * it, where aimed directions would mostly leave the cone (photon_emit_area_light_spread()). The
 * light's points are P = co + u Lu + v Lv with (u, v) in [-1/2, 1/2]^2 (the ellipse inscribed in
 * it for an ellipse light), Lu and Lv its axes times their lengths. A ray from P at an angle below
 * the half spread to the normal Ng goes at most z T across Ng while it advances z along it, and
 * meets caster k's bounding sphere (centre c, radius r) only at z <= dot(c - co, Ng) + r + e, e
 * being the light's extent along Ng (a sheared light's points lie off the plane through co): so
 * such a P lies within R = r + (dot(c - co, Ng) + r + e) T of c across Ng. Those points of the
 * light's plane fill an ellipse, whose box in (u, v) has the half widths R sqrt((G^-1)_uu) and
 * R sqrt((G^-1)_vv), G being the Gram matrix of Lu and Lv projected across Ng; clipped to the light,
 * it is caster k's box. With probability a the photon starts uniform in a box picked by its area,
 * otherwise uniform on the light, and its density in (u, v) is
 *
 *   pdf(u, v) = (1 - a) U + a N(u, v) / sum_k A_k,
 *
 * U being 1 (4 / pi for an ellipse) inside the light, N(u, v) the number of boxes that hold the
 * point and A_k their areas; a box's point outside an ellipse light emits nothing. Every point and
 * direction of the cone that can meet a caster keeps a non-zero density, also with a = 1. */
struct PhotonAreaAimFrame {
  float3 co;
  float3 Ng;
  float3 Pu;
  float3 Pv;
  float guu;
  float guv;
  float gvv;
  float det;
  float extent;
  float T;
};

ccl_device_inline void photon_area_aim_frame(const ccl_global KernelLight *klight,
                                             const float T,
                                             ccl_private PhotonAreaAimFrame *f)
{
  const float3 Ng = klight->area.dir;
  const float3 Lu = klight->area.axis_u * klight->area.len_u;
  const float3 Lv = klight->area.axis_v * klight->area.len_v;
  f->co = klight->co;
  f->Ng = Ng;
  f->Pu = Lu - Ng * dot(Lu, Ng);
  f->Pv = Lv - Ng * dot(Lv, Ng);
  f->guu = dot(f->Pu, f->Pu);
  f->guv = dot(f->Pu, f->Pv);
  f->gvv = dot(f->Pv, f->Pv);
  f->det = f->guu * f->gvv - sqr(f->guv);
  f->extent = 0.5f * (fabsf(dot(Lu, Ng)) + fabsf(dot(Lv, Ng)));
  f->T = T;
}

/* Caster k's distance along Ng from the light's farthest point, plus its radius: not positive if
 * the caster lies wholly behind the light. */
ccl_device_inline float photon_area_aim_depth(const ccl_private KernelPhotonEmit *emit,
                                              const ccl_private PhotonAreaAimFrame *f,
                                              const int k)
{
  return dot(float3(emit->casters[k].center) - f->co, f->Ng) + emit->casters[k].radius +
         f->extent;
}

/* The tangent of the largest angle a caster in front of the light fills, seen from its centre:
 * position aiming is used when the spread's half angle is below it. */
ccl_device_inline float photon_area_aim_tan(const ccl_private KernelPhotonEmit *emit,
                                            const ccl_private PhotonAreaAimFrame *f)
{
  float tan_max = 0.0f;
  for (int k = 0; k < emit->num_casters; k++) {
    if (!(photon_area_aim_depth(emit, f, k) > 0.0f)) {
      continue;
    }
    const float r = emit->casters[k].radius;
    const float dist_sq = len_squared(float3(emit->casters[k].center) - f->co);
    if (!(dist_sq > sqr(r))) {
      return FLT_MAX;
    }
    tan_max = fmaxf(tan_max, r / sqrtf(dist_sq - sqr(r)));
  }
  return tan_max;
}

/* Caster k's box (see above) as (u0, v0, u1, v1), and its area; 0 if it has none. */
ccl_device_inline float photon_area_aim_box(const ccl_private KernelPhotonEmit *emit,
                                            const ccl_private PhotonAreaAimFrame *f,
                                            const int k,
                                            ccl_private float4 *box)
{
  const float depth = photon_area_aim_depth(emit, f, k);
  if (!(f->det > 0.0f) || !(depth > 0.0f)) {
    return 0.0f;
  }
  const float R = emit->casters[k].radius + depth * f->T;
  const float3 e = f->co - float3(emit->casters[k].center);
  const float bu = dot(f->Pu, e);
  const float bv = dot(f->Pv, e);
  const float inv_det = 1.0f / f->det;
  const float cu = (f->guv * bv - f->gvv * bu) * inv_det;
  const float cv = (f->guv * bu - f->guu * bv) * inv_det;
  const float hu = R * sqrtf(f->gvv * inv_det);
  const float hv = R * sqrtf(f->guu * inv_det);
  const float u0 = fmaxf(cu - hu, -0.5f);
  const float u1 = fminf(cu + hu, 0.5f);
  const float v0 = fmaxf(cv - hv, -0.5f);
  const float v1 = fminf(cv + hv, 0.5f);
  if (!(u0 < u1 && v0 < v1)) {
    return 0.0f;
  }
  *box = make_float4(u0, v0, u1, v1);
  return (u1 - u0) * (v1 - v0);
}

/* A point uniform on the light in (u, v): the square, or the ellipse inscribed in it. */
ccl_device_inline float2 photon_area_uniform_uv(const bool is_ellipse, const float2 rand)
{
  return is_ellipse ? sample_uniform_disk(rand) * 0.5f :
                      make_float2(rand.x - 0.5f, rand.y - 0.5f);
}

#ifdef __PHOTON_GUIDE__
/* Guiding: photon_guide_cone_word() for the aim boxes of a narrow-spread area light, a caster's
 * table lying over its box's own (u, v). */
ccl_photon_guide_helper void photon_guide_box_word(const ccl_private KernelPhotonEmit *emit,
                                                   ccl_private PhotonLight *light,
                                                   const ccl_private PhotonAreaAimFrame *frame,
                                                   const float a,
                                                   const float2 uv,
                                                   const int picked,
                                                   const float total,
                                                   const float pdf_uv)
{
  if (!(pdf_uv > 0.0f)) {
    return;
  }
  int count = 0;
  int cell_caster = -1;
  int cell = 0;
  for (int k = 0; k < emit->num_casters; k++) {
    float4 box;
    if (photon_area_aim_box(emit, frame, k, &box) > 0.0f &&
        (k == picked || (uv.x >= box.x && uv.x <= box.z && uv.y >= box.y && uv.y <= box.w)))
    {
      count++;
      if (cell_caster < 0) {
        cell_caster = k;
        cell = photon_guide_cell(make_float2((uv.x - box.x) / (box.z - box.x),
                                             (uv.y - box.y) / (box.w - box.y)));
      }
    }
  }
  if (cell_caster >= 0) {
    photon_guide_path_inside(emit, light, cell_caster, cell, a * (float(count) / total) / pdf_uv);
  }
}

/* The point of a trained narrow-spread area light and its density in (u, v), as
 * photon_guide_emit_direction() for a cone. False where the point falls off an ellipse. */
ccl_photon_guide_helper bool photon_guide_area_uv(const ccl_private KernelPhotonEmit *emit,
                                                  ccl_private PhotonLight *light,
                                                  const ccl_private PhotonAreaAimFrame *frame,
                                                  const float a,
                                                  const float total,
                                                  const float uniform_uv,
                                                  const bool is_ellipse,
                                                  const float rand_aim,
                                                  const float2 rand_position,
                                                  ccl_private float2 *r_uv,
                                                  ccl_private float *r_pdf_uv)
{
  const ccl_global float *weight = emit->guide_weight + light->guide_emitter * emit->num_casters;
  const ccl_global KernelPhotonGuideTable *tables = emit->guide_tables +
                                                    light->guide_emitter * emit->num_casters;
  float total_weight = 0.0f;
  for (int k = 0; k < emit->num_casters; k++) {
    float4 box;
    if (photon_area_aim_box(emit, frame, k, &box) > 0.0f) {
      total_weight += weight[k];
    }
  }
  const float beta = (total_weight > 0.0f) ? emit->guide_beta : 0.0f;
  int picked = -1;
  int learned = -1;
  int learned_cell = 0;
  float2 uv;
  if (rand_aim < a) {
    const bool by_table = rand_aim < a * beta;
    const float target = by_table ? rand_aim / (a * beta) * total_weight :
                                    (rand_aim - a * beta) / (a * (1.0f - beta)) * total;
    float sum = 0.0f;
    int last = -1;
    float4 picked_box = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < emit->num_casters; k++) {
      float4 box;
      const float box_area = photon_area_aim_box(emit, frame, k, &box);
      const float step = by_table ? weight[k] : box_area;
      if (box_area > 0.0f && step > 0.0f) {
        last = k;
        picked_box = box;
        sum += step;
        if (target < sum) {
          break;
        }
      }
    }
    float2 rand = rand_position;
    if (by_table) {
      learned = last;
      learned_cell = photon_guide_table_sample(&tables[learned], &rand);
    }
    else {
      picked = last;
    }
    uv = make_float2(picked_box.x + (picked_box.z - picked_box.x) * rand.x,
                     picked_box.y + (picked_box.w - picked_box.y) * rand.y);
    if (is_ellipse && sqr(uv.x) + sqr(uv.y) > 0.25f) {
      return false;
    }
  }
  else {
    uv = photon_area_uniform_uv(is_ellipse, rand_position);
  }
  int count = 0;
  float pdf_learned = 0.0f;
  int cell_caster = -1;
  int cell = 0;
  for (int k = 0; k < emit->num_casters; k++) {
    float4 box;
    const float box_area = photon_area_aim_box(emit, frame, k, &box);
    if (!(box_area > 0.0f)) {
      continue;
    }
    const bool inside = (k == picked) ||
                        (uv.x >= box.x && uv.x <= box.z && uv.y >= box.y && uv.y <= box.w);
    if (inside) {
      count++;
    }
    if (inside || k == learned) {
      const int c = (k == learned) ?
                        learned_cell :
                        photon_guide_cell(make_float2((uv.x - box.x) / (box.z - box.x),
                                                      (uv.y - box.y) / (box.w - box.y)));
      if (cell_caster < 0) {
        cell_caster = k;
        cell = c;
      }
      pdf_learned += weight[k] * tables[k].density[c] / box_area;
    }
  }
  float pdf_aim = float(count) / total;
  if (beta > 0.0f) {
    pdf_aim = beta * pdf_learned / total_weight + (1.0f - beta) * pdf_aim;
  }
  const float pdf_uv = (1.0f - a) * uniform_uv + a * pdf_aim;
  if (cell_caster >= 0 && pdf_uv > 0.0f) {
    photon_guide_path_inside(emit, light, cell_caster, cell, a * pdf_aim / pdf_uv);
  }
  *r_uv = uv;
  *r_pdf_uv = pdf_uv;
  return true;
}
#endif /* __PHOTON_GUIDE__ */

/* Emit a photon from an area light whose Spread is below 180 degrees (see
 * PHOTON_SPREAD_COLLIMATED): its direction inside the spread cone (photon_spread_direction_sample()),
 * or along the normal below PHOTON_SPREAD_COLLIMATED; with casters, the aiming mixture of
 * directions (photon_emit_direction_aimed() with PHOTON_EMIT_SPREAD) where the cone is wider than
 * the casters look from the light, else aiming by position (PhotonAreaAimFrame). Out of line: inlined
 * into the photon trace it made every path 6% slower on OptiX (M3.T5), for lights that few scenes
 * have. */
ccl_device_noinline bool photon_emit_area_light_spread(KernelGlobals kg,
                                                       IntegratorState state,
                                                       const ccl_private KernelPhotonEmit *emit,
                                                       const uint photon_index,
                                                       ccl_private PhotonLight *light,
                                                       const float light_pdf,
                                                       const ccl_global KernelLight *klight,
                                                       const float T,
                                                       ccl_private Ray *ray,
                                                       ccl_private Spectrum *power)
{
  const bool collimated = (T < PHOTON_SPREAD_COLLIMATED);
  const float a = light->aim_probability;
  const bool is_ellipse = area_light_is_ellipse(&klight->area);
  /* The density in (u, v) of a point uniform on the light. */
  const float uniform_uv = is_ellipse ? 4.0f * M_1_PI_F : 1.0f;
  const float2 rand_position = photon_rng_2D(emit, photon_index, PHOTON_RNG_POSITION);

  PhotonAreaAimFrame frame;
  bool aim_position = false;
  float total = 0.0f;
  if (a > 0.0f) {
    photon_area_aim_frame(klight, T, &frame);
    if (collimated || T < photon_area_aim_tan(emit, &frame)) {
      aim_position = true;
      for (int k = 0; k < emit->num_casters; k++) {
        float4 box;
        total += photon_area_aim_box(emit, &frame, k, &box);
      }
      /* The aim share is below 1 in both Casters modes (the host's PHOTON_AIM_PROBABILITY), or 0
       * for a light that can't aim (M3.6.T3 item 6): where no point of the light reaches a caster
       * in its cone, the unaimed share still emits. */
      kernel_assert(total > 0.0f || a < 1.0f);
    }
  }

  float2 uv;
  float pdf_uv = uniform_uv;
  if (aim_position && total > 0.0f) {
    const float rand_aim = photon_rng_1D(emit, photon_index, PHOTON_RNG_AIM);
#ifdef __PHOTON_GUIDE__
    if (light->guide_emitter >= 0 && emit->guide_trained[light->guide_emitter]) {
      if (!photon_guide_area_uv(emit,
                                light,
                                &frame,
                                a,
                                total,
                                uniform_uv,
                                is_ellipse,
                                rand_aim,
                                rand_position,
                                &uv,
                                &pdf_uv))
      {
        return false;
      }
    }
    else
#endif
    {
      int picked = -1;
      if (rand_aim < a) {
        /* The box where the cumulative area passes the target, or the last one with an area. */
        const float target = rand_aim / a * total;
        float sum = 0.0f;
        float4 picked_box = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < emit->num_casters; k++) {
          float4 box;
          const float box_area = photon_area_aim_box(emit, &frame, k, &box);
          if (box_area > 0.0f) {
            picked = k;
            picked_box = box;
            sum += box_area;
            if (target < sum) {
              break;
            }
          }
        }
        uv = make_float2(picked_box.x + (picked_box.z - picked_box.x) * rand_position.x,
                         picked_box.y + (picked_box.w - picked_box.y) * rand_position.y);
        if (is_ellipse && sqr(uv.x) + sqr(uv.y) > 0.25f) {
          return false;
        }
      }
      else {
        uv = photon_area_uniform_uv(is_ellipse, rand_position);
      }
      int count = 0;
      for (int k = 0; k < emit->num_casters; k++) {
        float4 box;
        if (photon_area_aim_box(emit, &frame, k, &box) > 0.0f &&
            (k == picked ||
             (uv.x >= box.x && uv.x <= box.z && uv.y >= box.y && uv.y <= box.w)))
        {
          count++;
        }
      }
      pdf_uv = (1.0f - a) * uniform_uv + a * float(count) / total;
#ifdef __PHOTON_GUIDE__
      if (light->guide_emitter >= 0) {
        photon_guide_box_word(emit, light, &frame, a, uv, picked, total, pdf_uv);
      }
#endif
    }
  }
  else {
    /* The light's own sampling (also where every box is empty with a < 1). */
    uv = photon_area_uniform_uv(is_ellipse, rand_position);
  }
#ifdef __PHOTON_SPLIT__
  if (aim_position && total > 0.0f) {
    photon_split_note_start(
        light, PHOTON_SPLIT_MODE_BOX, pdf_uv, (1.0f - a) * uniform_uv, total, T);
  }
#endif
  /* The light's area is len_u len_v times (u, v)'s (photon_area_light_area()). */
  const float pdf_area = pdf_uv / (klight->area.len_u * klight->area.len_v);
  const float3 P = klight->co + klight->area.axis_u * (klight->area.len_u * uv.x) +
                   klight->area.axis_v * (klight->area.len_v * uv.y);

  const float3 Ng = klight->area.dir;
  float3 D = Ng;
  float pdf_direction = 1.0f;
  if (!collimated) {
    const float2 rand_direction = photon_rng_2D(emit, photon_index, PHOTON_RNG_DIRECTION);
    if (a == 0.0f || aim_position) {
      D = photon_spread_direction_sample(Ng, T, rand_direction);
      pdf_direction = photon_spread_direction_pdf(Ng, T, D);
    }
    else if (!photon_emit_direction_aimed(emit,
                                          photon_index,
                                          a,
                                          P,
                                          0.0f,
                                          PHOTON_EMIT_SPREAD,
                                          Ng,
                                          T,
                                          rand_direction,
                                          &D,
                                          &pdf_direction, light))
    {
      return false;
    }
  }
  if (!(pdf_direction > 0.0f) || !(pdf_area > 0.0f)) {
    return false;
  }

  /* Radiance leaving P in direction D, exactly as a camera path arriving along -D sees it; for
   * the beam, what light sampling gives a surface it lights: eval_fac with the attenuation pi and
   * pdf 1 (area_light_eval() with tan_half_spread 0), per unit area across the beam. */
  float eval_fac;
  float cos_light = 1.0f;
  if (collimated) {
    eval_fac = M_1_PI_F * fabsf(klight->area.invarea) * M_PI_F;
  }
  else {
    cos_light = dot(D, Ng);
    if (cos_light <= 0.0f) {
      return false;
    }
    eval_fac = area_light_eval_from_intersection(klight, P + D, -D, 1.0f).eval_fac;
  }
  if (eval_fac == 0.0f) {
    return false;
  }
  const float time = light->time;
  Spectrum emission;
  if (!photon_emit_shader_eval(kg, state, light, P, D, time, &emission)) {
    return false;
  }

  *power = emission * (eval_fac * cos_light / (pdf_area * pdf_direction * light_pdf) *
                       emit->inv_num_paths);

  photon_emit_ray(ray, P, D, time);
  return !is_zero(*power);
}

/* Emit a photon from an area light: uniform position, cosine-weighted direction (with casters, the
 * aiming mixture from that position). Returns false if the light emits nothing in the sampled
 * direction. Spread below 180 degrees: photon_emit_area_light_spread(). */
ccl_device bool photon_emit_area_light(KernelGlobals kg,
                                       IntegratorState state,
                                       const ccl_private KernelPhotonEmit *emit,
                                       const uint photon_index,
                                       ccl_private PhotonLight *light,
                                       const float light_pdf,
                                       ccl_private Ray *ray,
                                       ccl_private Spectrum *power)
{
  const ccl_global KernelLight *klight = &kernel_data_fetch(lights, light->id);
  /* Uniform on the light's real area: invarea is 1 / area only with Normalize on. */
  const float area = photon_area_light_area(&klight->area);
  if (!(area > 0.0f)) {
    return false;
  }
  const float pdf_area = 1.0f / area;
  if (klight->area.tan_half_spread != FLT_MAX) {
    return photon_emit_area_light_spread(kg,
                                         state,
                                         emit,
                                         photon_index,
                                         light,
                                         light_pdf,
                                         klight,
                                         klight->area.tan_half_spread,
                                         ray,
                                         power);
  }

  const float3 half_u = klight->area.axis_u * (0.5f * klight->area.len_u);
  const float3 half_v = klight->area.axis_v * (0.5f * klight->area.len_v);
  const float2 rand_position = photon_rng_2D(emit, photon_index, PHOTON_RNG_POSITION);
  const float3 P = klight->co + (area_light_is_ellipse(&klight->area) ?
                                     ellipse_sample(half_u, half_v, rand_position) :
                                     rectangle_sample(half_u, half_v, rand_position));

  /* Area lights emit on the side their normal points to. */
  const float3 Ng = klight->area.dir;
  const float2 rand_direction = photon_rng_2D(emit, photon_index, PHOTON_RNG_DIRECTION);
  float3 D;
  float pdf_direction;
  if (light->aim_probability == 0.0f) {
    sample_cos_hemisphere(Ng, rand_direction, &D, &pdf_direction);
  }
  else if (!photon_emit_direction_aimed(emit,
                                        photon_index,
                                        light->aim_probability,
                                        P,
                                        0.0f,
                                        PHOTON_EMIT_COSINE,
                                        Ng,
                                        0.0f,
                                        rand_direction,
                                        &D,
                                        &pdf_direction, light))
  {
    return false;
  }
  const float cos_light = dot(D, Ng);
  if (pdf_direction <= 0.0f || cos_light <= 0.0f) {
    return false;
  }

  /* Radiance leaving P in direction D, exactly as a camera path arriving along -D sees it. */
  const float time = light->time;
  const LightEval light_eval = area_light_eval_from_intersection(klight, P + D, -D, 1.0f);
  if (light_eval.eval_fac == 0.0f) {
    return false;
  }
  Spectrum emission;
  if (!photon_emit_shader_eval(kg, state, light, P, D, time, &emission)) {
    return false;
  }

  *power = emission * (light_eval.eval_fac * cos_light / (pdf_area * pdf_direction * light_pdf) *
                       emit->inv_num_paths);

  photon_emit_ray(ray, P, D, time);
  return !is_zero(*power);
}

/* The emissive triangle of a mesh emitter as a camera ray from P along -light->D sees it at
 * distance t: the shader data that light sampling sets up to evaluate a triangle light
 * (integrate_light_nee()), which is also what a ray that hits the triangle gets. */
ccl_device_inline void photon_mesh_light_setup(KernelGlobals kg,
                                               const ccl_private PhotonLight *light,
                                               const float3 P,
                                               const float t,
                                               ccl_private ShaderData *emission_sd)
{
  Ray camera_ray ccl_optional_struct_init;
  photon_emit_ray(&camera_ray, P, -light->D, light->time);
  camera_ray.tmax = t;

  Intersection isect ccl_optional_struct_init;
  isect.t = t;
  isect.u = light->u;
  isect.v = light->v;
  isect.prim = light->prim;
  isect.object = light->object;
  isect.type = kernel_data_fetch(objects, light->object).primitive_type;

  shader_setup_from_ray(kg, emission_sd, &camera_ray, &isect);
}

/* The emission of a mesh emitter's triangle toward P at distance t, evaluated as light sampling
 * evaluates a triangle light (integrate_light_nee()): the light nodes of the surface shader, with
 * PATH_RAY_EMISSION for the Light Path node. A camera ray that hits the triangle evaluates the
 * shader with its own ray type instead, which photons don't know (decision D21). */
ccl_device Spectrum photon_mesh_light_shader_eval(KernelGlobals kg,
                                                  IntegratorState state,
                                                  const ccl_private PhotonLight *light,
                                                  const float3 P,
                                                  const float t)
{
  ShaderDataCausticsStorage emission_sd_storage;
  ccl_private ShaderData *emission_sd = AS_SHADER_DATA(&emission_sd_storage);
  photon_mesh_light_setup(kg, light, P, t, emission_sd);
  photon_surface_shader_eval<KERNEL_FEATURE_NODE_MASK_SURFACE_LIGHT>(
      kg, state, emission_sd, nullptr, PATH_RAY_VISIBILITY_NONE, PATH_RAY_EMISSION);
  /* SR_CACHE_MISS never happens on CPU; on the GPU it is counted (photon_gpu_cache_miss()). */
  return surface_shader_emission(emission_sd);
}

/* The flags light sampling gives the triangles of a mesh emitter, without SHADER_USE_MIS: the
 * object's ray visibility as light_object_visibility_flags() packs it (the bits that matter to
 * photons), and SHADER_CAST_SHADOW, which every surface shader id has. */
ccl_device_inline int photon_mesh_light_shader_flags(KernelGlobals kg, const int object)
{
  const uint visibility = kernel_data_fetch(objects, object).visibility;
  int flags = SHADER_CAST_SHADOW;
  if (!(visibility & PATH_RAY_VISIBILITY_DIFFUSE)) {
    flags |= SHADER_EXCLUDE_DIFFUSE;
  }
  if (!(visibility & PATH_RAY_VISIBILITY_GLOSSY)) {
    flags |= SHADER_EXCLUDE_GLOSSY;
  }
  if (!(visibility & PATH_RAY_VISIBILITY_TRANSMIT)) {
    flags |= SHADER_EXCLUDE_TRANSMIT;
  }
  return flags;
}

/* Emit a photon from an emissive triangle of a mesh emitter: a triangle picked by the emitter's
 * CDF, a uniform position on it, and a direction cosine-weighted on both sides (with casters, the
 * aiming mixture from that position). The surface emits on both sides unless its shader says
 * otherwise, whatever Emission Sampling is: that setting only chooses the sides light sampling
 * serves, which `light` records as SHADER_USE_MIS for the side the photon leaves from.
 *
 * The photon's power is the emission times |cos| over the density of the sample,
 *
 *   P(triangle) / area * pdf(direction) * P(emitter),
 *
 * over the number of paths. A constant emission is in the power from the start; any other is
 * evaluated at the photon's first scattering vertex, with the ray length a camera path there sees
 * (photon_light_connect()). Returns false if the photon carries nothing. */
ccl_device bool photon_emit_mesh_light(KernelGlobals kg,
                                       const ccl_private KernelPhotonEmit *emit,
                                       const uint photon_index,
                                       const ccl_private KernelPhotonMeshEmitter *emitter,
                                       ccl_private PhotonLight *light,
                                       const float light_pdf,
                                       ccl_private Ray *ray,
                                       ccl_private Spectrum *power)
{
  /* A triangle by the emitter's CDF or, with probability PHOTON_MESH_TRIANGLE_UNIFORM, any of
   * them alike, as the emitter itself is picked: a triangle whose step in the float CDF rounds
   * to zero still emits. Its probability is read from the table it is picked with. */
  const float *cdf = emit->mesh_cdf + emitter->cdf_offset;
  const float rand_triangle = photon_rng_1D(emit, photon_index, PHOTON_RNG_TRIANGLE);
  int index;
  if (rand_triangle < PHOTON_MESH_TRIANGLE_UNIFORM) {
    index = min(int(rand_triangle * (float(emitter->num_prims) / PHOTON_MESH_TRIANGLE_UNIFORM)),
                emitter->num_prims - 1);
  }
  else {
    index = photon_cdf_pick(cdf,
                            emitter->num_prims,
                            (rand_triangle - PHOTON_MESH_TRIANGLE_UNIFORM) /
                                (1.0f - PHOTON_MESH_TRIANGLE_UNIFORM));
  }
  const float triangle_pdf = (1.0f - PHOTON_MESH_TRIANGLE_UNIFORM) *
                                 (cdf[index + 1] - cdf[index]) +
                             PHOTON_MESH_TRIANGLE_UNIFORM / float(emitter->num_prims);
  const int object = emitter->object;
  const int prim = emit->mesh_prims[emitter->prim_offset + index];

  /* The triangle in world space, as triangle_light_sample() has it. */
  const float time = light->time;
  float3 V[3];
  triangle_world_space_vertices(kg, object, prim, time, V);
  float3 N0 = cross(V[1] - V[0], V[2] - V[0]);
  if (kernel_data_fetch(object_flag, object) & SD_OBJECT_NEGATIVE_SCALE) {
    N0 = -N0;
  }
  float len_N0 = 0.0f;
  const float3 Ng = safe_normalize_len(N0, &len_N0);
  const float area = 0.5f * len_N0;
  if (!(area > 0.0f)) {
    return false;
  }

  /* Uniform position (the area sampling of triangle_light_sample()). */
  const float2 rand_position = photon_rng_2D(emit, photon_index, PHOTON_RNG_POSITION);
  float u = rand_position.x;
  float v = rand_position.y;
  if (v > u) {
    u *= 0.5f;
    v -= u;
  }
  else {
    v *= 0.5f;
    u -= v;
  }
  const float3 P = (1.0f - u - v) * V[0] + u * V[1] + v * V[2];

  const float2 rand_direction = photon_rng_2D(emit, photon_index, PHOTON_RNG_DIRECTION);
  float3 D;
  float pdf_direction;
  if (light->aim_probability == 0.0f) {
    D = photon_emit_direction_sample(PHOTON_EMIT_COSINE_TWO_SIDED, Ng, 0.0f, rand_direction);
    pdf_direction = photon_emit_direction_pdf(PHOTON_EMIT_COSINE_TWO_SIDED, Ng, 0.0f, D);
  }
  else if (!photon_emit_direction_aimed(emit,
                                        photon_index,
                                        light->aim_probability,
                                        P,
                                        0.0f,
                                        PHOTON_EMIT_COSINE_TWO_SIDED,
                                        Ng,
                                        0.0f,
                                        rand_direction,
                                        &D,
                                        &pdf_direction, light))
  {
    return false;
  }
  const float cos_light = fabsf(dot(D, Ng));
  if (pdf_direction <= 0.0f || cos_light <= 0.0f) {
    return false;
  }

  const int shader = kernel_data_fetch(tri_shader, prim);
  Spectrum emission = one_spectrum();
  light->shader_at_vertex = !surface_shader_constant_emission(kg, shader, &emission);
  if (light->shader_at_vertex) {
    emission = one_spectrum();
  }

  /* Light sampling serves the side the shading point is on if the shader has multiple importance
   * for it, the side being told by the normal as triangle_light_sample() tells it. */
  const int shader_flag = kernel_data_fetch(shaders, shader & SHADER_MASK).flags;
  if (shader_flag & ((dot(D, N0) < 0.0f) ? SD_MIS_BACK : SD_MIS_FRONT)) {
    light->shader_flags |= SHADER_USE_MIS;
  }
  light->prim = prim;
  light->u = u;
  light->v = v;
  light->leaves_back = (dot(D, N0) < 0.0f);

  *power = emission *
           (cos_light * area / (triangle_pdf * pdf_direction * light_pdf) * emit->inv_num_paths);

  /* The ray leaves the triangle itself. */
  photon_emit_ray(ray, P, D, time);
  ray->self.object = object;
  ray->self.prim = prim;
  return !is_zero(*power);
}

/* Emit a photon from a point or spot light of radius r.
 *
 * Camera paths see such a light along the lines that pass within r of its centre, with the same
 * radiance on each of them (eval_fac, the spot attenuation of the line's direction and the light's
 * shader): a sphere of radius r with Soft Falloff off, and with it on, a disk of radius r through
 * the centre that faces the camera path's vertex. Such lines are sampled as a direction (uniform
 * on the sphere, or in the cone that bounds the spot's spread) and a point uniform on the disk of
 * radius r through the centre perpendicular to it: pdf p(D) / (pi r^2) in the measure of lines,
 * area perpendicular to the direction times solid angle, in which radiance is the flux density.
 *
 * - Sphere: the photon starts where its line leaves the sphere, where camera paths hit the light,
 *   and the light is evaluated there.
 * - Soft Falloff: which lines are lit depends on the camera path's vertex, which for the photon is
 *   its first scattering vertex. Every line through that vertex's disk is one of the lines above,
 *   so the photon starts in the centre plane, and photon_light_connect() keeps it if its line
 *   crosses the disk, evaluating the light there as the camera path does.
 * - Radius 0: light sampling sees a point of intensity eval_fac (radiance times area) and camera
 *   paths can't hit it. Photons emit that intensity from the centre, the limit of a small light,
 *   so they give caustics through glass that path tracing can't find. */
ccl_device bool photon_emit_point_light(KernelGlobals kg,
                                        IntegratorState state,
                                        const ccl_private KernelPhotonEmit *emit,
                                        const uint photon_index,
                                        ccl_private PhotonLight *light,
                                        const float light_pdf,
                                        ccl_private Ray *ray,
                                        ccl_private Spectrum *power)
{
  const int light_id = light->id;
  const ccl_global KernelLight *klight = &kernel_data_fetch(lights, light_id);
  const float radius = klight->spot.radius;

  const float2 rand_direction = photon_rng_2D(emit, photon_index, PHOTON_RNG_DIRECTION);
  float3 D;
  float pdf_direction;
  if (light->aim_probability != 0.0f) {
    /* Aimed from the centre, at the casters' spheres grown by the radius: the lines of the light
     * along a direction pass within r of the centre, so some of them meet a caster exactly if the
     * direction lies in that cone. */
    const bool is_spot = (klight->type == LIGHT_SPOT);
    if (!photon_emit_direction_aimed(emit,
                                     photon_index,
                                     light->aim_probability,
                                     klight->co,
                                     radius,
                                     is_spot ? PHOTON_EMIT_CONE : PHOTON_EMIT_SPHERE,
                                     is_spot ? float3(klight->spot.dir) :
                                               make_float3(0.0f, 0.0f, 1.0f),
                                     is_spot ? klight->spot.cos_half_larger_spread : -1.0f,
                                     rand_direction,
                                     &D,
                                     &pdf_direction, light))
    {
      return false;
    }
  }
  else if (klight->type == LIGHT_SPOT) {
    /* The spot's attenuation is zero outside this cone (wider than the spot angle under
     * non-uniform scaling, see spot_light_sample()). */
    float cos_theta;
    D = sample_uniform_cone(klight->spot.dir,
                            1.0f - klight->spot.cos_half_larger_spread,
                            rand_direction,
                            &cos_theta,
                            &pdf_direction);
  }
  else {
    D = sample_uniform_sphere(rand_direction);
    pdf_direction = 0.25f * M_1_PI_F;
  }
  if (!(pdf_direction > 0.0f)) {
    return false;
  }

  float3 P = klight->co;
  float line_area = 1.0f;
  if (radius > 0.0f) {
    const float3 offset = disk_light_sample(
                              D, photon_rng_2D(emit, photon_index, PHOTON_RNG_POSITION)) *
                          radius;
    P += offset;
    line_area = M_PI_F * sqr(radius);
    if (klight->spot.is_sphere) {
      P += D * safe_sqrtf(sqr(radius) - len_squared(offset));
    }
  }

  const float time = light->time;
  const float factor = line_area / (pdf_direction * light_pdf) * emit->inv_num_paths;
  if (radius > 0.0f && !klight->spot.is_sphere) {
    /* Soft Falloff: the light is evaluated by photon_light_connect(). */
    *power = make_spectrum(factor);
  }
  else {
    /* What a camera path sees along the line: where it hits the sphere, or what light sampling
     * sees of a point. */
    Intersection isect = photon_light_isect(light_id, klight->object_id, 1.0f);
    const LightEval light_eval = light_eval_from_intersection(
        kg, &isect, P + D, -D, D, PATH_RAY_FLAG_NONE);
    if (light_eval.eval_fac == 0.0f) {
      return false;
    }
    Spectrum emission;
    if (!photon_emit_shader_eval(kg, state, light, P, D, time, &emission)) {
      return false;
    }
    *power = emission * (light_eval.eval_fac * factor);
  }

  photon_emit_ray(ray, P, D, time);
  return !is_zero(*power);
}

/* Emit a photon from a sun light.
 *
 * Camera paths see a sun of angle > 0 in the directions of a cone around its axis, with the same
 * radiance in each (eval_fac and the light's shader, which sees the distance FLT_MAX): light
 * sampling picks them uniformly (sun_light_sample()), and BSDF-sampled rays that leave the scene
 * in them hit the light. As for point lights, the photon samples a line: a direction as light
 * sampling picks it, and a point uniform on a disk perpendicular to it that covers the bounding
 * sphere of the scene's geometry (KernelPhotonEmit::bounds_*), so every line in that direction
 * that meets the scene crosses the disk. Its power is the radiance times the disk's area over the
 * direction's pdf: on average the light's irradiance (normal to it) times the disk's area, up to
 * the factor 2 / (1 + cos(angle / 2)) between the cone's solid angle and its projection.
 *
 * Light sampling sees a sun of angle 0 from its axis only, with pdf 1, as irradiance eval_fac
 * times the strength, and camera paths can't hit it. The photon takes that direction and power,
 * the limit of a small sun, so it gives caustics through glass that path tracing can't find. */
template<bool extended>
ccl_device bool photon_emit_sun_light(KernelGlobals kg,
                                      IntegratorState state,
                                      const ccl_private KernelPhotonEmit *emit,
                                      const uint photon_index,
                                      ccl_private PhotonLight *light,
                                      const float light_pdf,
                                      ccl_private Ray *ray,
                                      ccl_private Spectrum *power)
{
  const ccl_global KernelLight *klight = &kernel_data_fetch(lights, light->id);
  const float radius = emit->bounds_radius;
  if (!(radius > 0.0f)) {
    return false;
  }

  /* The direction the light travels in, as sun_light_sample() picks it (the axis for angle 0). */
  float cos_theta;
  float pdf_direction;
  const float3 D = sample_uniform_cone(klight->co,
                                       klight->sun.one_minus_cosangle,
                                       photon_rng_2D(emit, photon_index, PHOTON_RNG_DIRECTION),
                                       &cos_theta,
                                       &pdf_direction);
  if (!(pdf_direction > 0.0f)) {
    return false;
  }

  /* Start on the disk through the sphere's centre, moved back by the radius: outside the sphere,
   * so the photon's first segment crosses all of it. With casters, mostly on their disks. */
  const float2 rand_position = photon_rng_2D(emit, photon_index, PHOTON_RNG_POSITION);
  float3 P;
  float pdf_area = 0.0f;
  const bool aimed = (light->aim_probability != 0.0f);
  if (!aimed) {
    const float3 offset = disk_light_sample(D, rand_position) * radius;
    P = float3(emit->bounds_center) + offset - D * radius;
  }
  else if (!photon_sun_start_aimed<extended>(
               emit, photon_index, light->aim_probability, D, rand_position, &P, &pdf_area, light))
  {
    return false;
  }

  const float time = light->time;
  Spectrum emission;
  if (!photon_emit_shader_eval(kg, state, light, P, D, time, &emission)) {
    return false;
  }
  if (!aimed) {
    const float disk_area = M_PI_F * sqr(radius);
    *power = emission * (klight->sun.eval_fac * disk_area / (pdf_direction * light_pdf) *
                         emit->inv_num_paths);
  }
  else {
    *power = emission *
             (klight->sun.eval_fac / (pdf_area * pdf_direction * light_pdf) * emit->inv_num_paths);
  }

  photon_emit_ray(ray, P, D, time);
  return !is_zero(*power);
}

/* A direction toward the sky for a photon of the world: the sun and map parts of the background
 * light's sampler (background_light_sample()) mixed by their weights, and with probability
 * PHOTON_WORLD_UNIFORM any direction alike. Never the portal part, which needs a shading point.
 * The map exists whenever the world has a background light; with portals and Multiple Importance
 * off its weight is zero for light sampling, which then relies on the portals, so here it counts
 * as one. A world without a background light is sampled uniformly. Photons have no second
 * sampler to fall back on as camera paths have, hence the uniform share: every direction keeps a
 * density, also where the map's pixels are black. A map that is black everywhere is left out.
 * `pdf` is the mixture's density in solid angle. */
ccl_device float3 photon_world_direction_sample(KernelGlobals kg,
                                                float2 rand,
                                                ccl_private float *pdf)
{
  const int map_res_y = kernel_data.background.map_res_y;
  const bool has_light = (kernel_data.background.map_res_x > 0 && map_res_y > 0);
  /* A map whose total is zero (the last entry's function value) is black in every pixel: it has
   * no density anywhere, and sampling it would send its share of the photons to one corner. */
  const bool has_map = has_light &&
                       kernel_data_fetch(light_background_marginal_cdf, map_res_y).x > 0.0f;
  float sun_pdf = has_light ? kernel_data.background.sun_weight : 0.0f;
  float map_pdf = has_map ? max(kernel_data.background.map_weight, 1.0f) : 0.0f;
  float uniform_pdf = 1.0f;
  if (sun_pdf + map_pdf > 0.0f) {
    uniform_pdf = PHOTON_WORLD_UNIFORM;
    const float scale = (1.0f - uniform_pdf) / (sun_pdf + map_pdf);
    sun_pdf *= scale;
    map_pdf *= scale;
  }

  float3 D;
  float sun_D_pdf = 0.0f;
  float map_D_pdf = 0.0f;
  if (rand.x < sun_pdf) {
    rand.x = min(rand.x / sun_pdf, 0.99999994f);
    D = background_sun_sample(kg, rand, &sun_D_pdf);
    map_D_pdf = (map_pdf != 0.0f) ? background_map_pdf(kg, D) : 0.0f;
  }
  else if (rand.x < sun_pdf + map_pdf) {
    rand.x = min((rand.x - sun_pdf) / map_pdf, 0.99999994f);
    D = background_map_sample(kg, rand, &map_D_pdf);
    sun_D_pdf = (sun_pdf != 0.0f) ? background_sun_pdf(kg, D) : 0.0f;
  }
  else {
    rand.x = min((rand.x - sun_pdf - map_pdf) / uniform_pdf, 0.99999994f);
    D = sample_uniform_sphere(rand);
    sun_D_pdf = (sun_pdf != 0.0f) ? background_sun_pdf(kg, D) : 0.0f;
    map_D_pdf = (map_pdf != 0.0f) ? background_map_pdf(kg, D) : 0.0f;
  }
  *pdf = sun_pdf * sun_D_pdf + map_pdf * map_D_pdf + uniform_pdf * M_1_4PI_F;
  return D;
}

/* Emit a photon from the world.
 *
 * The world is a distant emitter: a camera path gets its radiance along every ray that leaves the
 * scene, if the world is visible to the ray's type (integrate_background()), and by light sampling
 * if the world has a background light, which exists with portals, or with Multiple Importance on
 * and a shader that varies (LightManager::test_enabled_lights()). A plain colour is reached by
 * hits only, like a mesh side that light sampling doesn't serve. As for a sun, the photon samples
 * a line: a direction (photon_world_direction_sample()) and a point on the disk perpendicular to
 * it that covers the scene, or with casters mostly on the casters' disks
 * (photon_sun_start_aimed()). Its power is the world's radiance over the density of the line,
 * over the emitter's probability and the number of paths.
 *
 * The world shader is evaluated here, as light sampling evaluates it (integrate_light_nee(): the
 * light nodes with PATH_RAY_EMISSION and no ray type, where a ray that leaves the scene evaluates
 * it with its own type, decision D21), or taken from its constant. So a photon from a black part
 * of the sky ends here, and a shader that reads the ray's origin sees the photon's start point.
 * Returns false if the photon carries nothing. */
template<bool extended>
ccl_device bool photon_emit_world(KernelGlobals kg,
                                  IntegratorState state,
                                  const ccl_private KernelPhotonEmit *emit,
                                  const uint photon_index,
                                  ccl_private PhotonLight *light,
                                  const float light_pdf,
                                  ccl_private Ray *ray,
                                  ccl_private Spectrum *power)
{
  const float radius = emit->bounds_radius;
  if (!(radius > 0.0f)) {
    return false;
  }

  /* The direction the light comes from, and the one it travels in. */
  float pdf_direction = 0.0f;
  const float3 sky_D = photon_world_direction_sample(
      kg, photon_rng_2D(emit, photon_index, PHOTON_RNG_DIRECTION), &pdf_direction);
  if (!(pdf_direction > 0.0f)) {
    return false;
  }
  const float3 D = -sky_D;

  /* The start point, as a sun's photon has it (photon_emit_sun_light()). */
  const float2 rand_position = photon_rng_2D(emit, photon_index, PHOTON_RNG_POSITION);
  float3 P;
  float pdf_area = 0.0f;
  if (light->aim_probability == 0.0f) {
    P = float3(emit->bounds_center) + disk_light_sample(D, rand_position) * radius - D * radius;
    pdf_area = 1.0f / (M_PI_F * sqr(radius));
  }
  else if (!photon_sun_start_aimed<extended>(
               emit, photon_index, light->aim_probability, D, rand_position, &P, &pdf_area, light))
  {
    return false;
  }

  const float time = light->time;
  Spectrum emission = zero_spectrum();
  if (!surface_shader_constant_emission(kg, kernel_data.background.surface_shader, &emission)) {
    ShaderDataTinyStorage emission_sd_storage;
    ccl_private ShaderData *emission_sd = AS_SHADER_DATA(&emission_sd_storage);
    /* No ray differential: below the importance map's clamp (background_light_clamp_dD()). */
    shader_setup_from_background(kg, emission_sd, P, sky_D, 0.0f, time);
    photon_surface_shader_eval<KERNEL_FEATURE_NODE_MASK_SURFACE_LIGHT>(
        kg, state, emission_sd, nullptr, PATH_RAY_VISIBILITY_NONE, PATH_RAY_EMISSION);
    /* SR_CACHE_MISS never happens on CPU; on the GPU it is counted (photon_gpu_cache_miss()). */
    emission = surface_shader_background(emission_sd);
  }

  *power = emission * (emit->inv_num_paths / (pdf_direction * pdf_area * light_pdf));
  photon_emit_ray(ray, P, D, time);
  return !is_zero(*power);
}

/* Shading-normal correction that turns the weight of a delta closure, sampled from the photon's
 * side, into its adjoint for light transport (Veach 1997, eq. 5.19), with the closure's own normal
 * N: a bump or normal map gives each closure its own. wi points toward the light side, wo is the
 * sampled direction. */
ccl_device_inline float photon_shading_normal_correction(const float3 N,
                                                         const float3 Ng,
                                                         const float3 wi,
                                                         const float3 wo)
{
  const float denom = fabsf(dot(wi, Ng)) * fabsf(dot(wo, N));
  if (denom <= 1e-8f) {
    return 0.0f;
  }
  return fabsf(dot(wi, N)) * fabsf(dot(wo, Ng)) / denom;
}

/* Probability that surface_shader_bsdf_bssrdf_pick() picks a transparent closure of sd. */
ccl_device_inline float photon_transparent_pick_pdf(const ccl_private ShaderData *sd)
{
  float sum_sample_weight = 0.0f;
  float sum_transparent = 0.0f;
  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];
    if (CLOSURE_IS_BSDF_OR_BSSRDF(sc->type)) {
      sum_sample_weight += sc->sample_weight;
      if (CLOSURE_IS_BSDF_TRANSPARENT(sc->type)) {
        sum_transparent += sc->sample_weight;
      }
    }
  }
  return (sum_sample_weight > 0.0f) ? sum_transparent / sum_sample_weight : 0.0f;
}

/* Random Walk subsurface scattering as a diffuse closure of the same weight and normal (decision
 * D41), as stock replaces Christensen-Burley after a diffuse bounce (bssrdf_setup()): photons
 * don't run the walk, so they bounce off such a surface diffusely, on its own side, and a camera
 * path's walk is read the same way at the photon's vertices. Burley is a diffuse closure here
 * already, since photons shade with PATH_RAY_DIFFUSE_ANCESTOR: only Random Walk sets SR_BSSRDF. */
ccl_device_inline void photon_bssrdf_to_diffuse(ccl_private ShaderData *sd)
{
  if (!(sd->runtime_flag & SR_BSSRDF)) {
    return;
  }
  for (int i = 0; i < sd->num_closure; i++) {
    ccl_private ShaderClosure *sc = &sd->closure[i];
    if (CLOSURE_IS_BSSRDF(sc->type)) {
      /* What bsdf_diffuse_setup() makes of the weight; the closure's base holds N. */
      sc->type = CLOSURE_BSDF_DIFFUSE_ID;
      sc->sample_weight = fabsf(average(sc->weight));
    }
  }
  sd->runtime_flag = (sd->runtime_flag & ~SR_BSSRDF) | SR_BSDF | SR_BSDF_HAS_EVAL;
}

/* M3.13.T1: the photon has no screen pixel. Use the camera's estimate at the physical
 * hit, independent of the length of either the light ray or the synthetic reverse ray.
 * A Bump node applies its own Filter Width, so leave the pixel width unscaled here. */
ccl_photon_outline float2 photon_shader_pixel(const ccl_private KernelPhotonEmit *emit,
                                              const float3 P)
{
  const ccl_private KernelPhotonFootprint *fp = &emit->footprint;
  float width = fp->width;
  if (fp->angle > 0.0f) {
    width += fp->angle * len(P - float3(fp->origin));
  }
  if (!(width > 0.0f) || !isfinite_safe(width)) {
    width = fp->fallback;
  }
  return make_float2(width, fp->angle);
}

/* M3.13.T1: stock setup picks the facing normal and tangents. Solve again on each
 * side so UV and Generated get the same pixel size as Position. Keep ray widths zero. */
ccl_device_inline float2 photon_setup_from_ray(KernelGlobals kg,
                                               ccl_private ShaderData *sd,
                                               const ccl_private Ray *ray,
                                               const ccl_private Intersection *isect,
                                               const ccl_private KernelPhotonEmit *emit,
                                               float2 pixel)
{
  shader_setup_from_ray(kg, sd, ray, isect);
  if (emit && emit->footprint.fallback > 0.0f) {
    pixel = photon_shader_pixel(emit, sd->P);
  }
  if (pixel.x > 0.0f) {
    sd->dP = pixel.x;
    sd->dI = pixel.y;
    differential_dudv_compact(&sd->du, &sd->dv, sd->dPdu, sd->dPdv, sd->dP, sd->Ng);
  }
  return pixel;
}

/* Set up and shade the photon's vertex as a path arriving along `ray` sees it, with the photon's
 * wavelength and as reached by a diffuse reflection: a diffuse ray, with the caustics cut (`cut`,
 * the kept shading) or without it (the full shading). S1 (M3.T8-B): the cut follows
 * PATH_RAY_PHOTON_CUT, not the Diffuse bit (CAUSTICS_CUT_VISIBILITY()), so the Light Path node and
 * OSL's raytype() read a diffuse ray in both, as at the camera path's vertex. */
ccl_device_inline void photon_shade(KernelGlobals kg,
                                    IntegratorState state,
                                    ccl_private ShaderData *sd,
                                    const ccl_private Ray *ray,
                                    const ccl_private Intersection *isect,
                                    const float rand_wavelength,
                                    const bool cut,
                                    const float2 pixel)
{
  photon_setup_from_ray(kg, sd, ray, isect, nullptr, pixel);
#ifdef __SPECTRAL__
  if (sd->shader_flag & SD_REQUIRES_WAVELENGTH) {
    /* Same wavelength for the whole path, like camera paths. */
    sd->rand_wavelength = rand_wavelength;
  }
#endif
  photon_surface_shader_eval<KERNEL_FEATURE_NODE_MASK_SURFACE>(
      kg,
      state,
      sd,
      nullptr,
      PATH_RAY_VISIBILITY_DIFFUSE,
      PATH_RAY_REFLECT | PATH_RAY_DIFFUSE_ANCESTOR | (cut ? PATH_RAY_PHOTON_CUT : 0u));
  photon_bssrdf_to_diffuse(sd);
#ifndef __SPECTRAL__
  (void)rand_wavelength;
#endif
}

/* The ray along which a camera path arrives at P from direction wo. Shader setup from it is the
 * camera path's: for triangles only wi and the side the normals face change. */
ccl_device_inline Ray photon_camera_side_ray(const ccl_private Ray *ray,
                                             const ccl_private Intersection *isect,
                                             const float3 P,
                                             const float3 wo)
{
  Ray camera_ray = *ray;
  camera_ray.P = P + wo * isect->t;
  camera_ray.D = -wo;
  return camera_ray;
}

/* Microfacet closures narrower than this (alpha_x * alpha_y) are sharp lobes unless they are
 * deltas (alpha_is_almost_specular()): weighted as deltas are (see the top). Below it the
 * camera side's evaluation over even a pdf from evaluation (photon_bsdf_sample_closure()) is off
 * at refraction, where the two sides' half vectors round differently (+26% at roughness 0.02,
 * 0.02% at 0.05 in a float model of it); the delta weight leaves out what the camera side's
 * shading scales by its own angle (below 0.05% for glass at this roughness, Principled's coat
 * albedo more). PHOTON_SHARP_ALPHA_SQUARED is defined in photon_caustics_types.h, where the
 * roughness threshold's lower bound (scene/integrator.cpp) reads it too. */

/* Whether sc is a GGX or Beckmann closure (reflection, refraction, glass, thin-glass
 * transmission), whose evaluation computes the distribution term D from the half vector of its
 * two directions. */
ccl_device_inline bool photon_closure_is_microfacet(const ccl_private ShaderClosure *sc)
{
  switch (sc->type) {
    case CLOSURE_BSDF_MICROFACET_GGX_ID:
    case CLOSURE_BSDF_MICROFACET_BECKMANN_ID:
    case CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID:
    case CLOSURE_BSDF_MICROFACET_BECKMANN_REFRACTION_ID:
    case CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID:
    case CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID:
    case CLOSURE_BSDF_THIN_GLASS_TRANSMISSION_ID:
      return true;
    default:
      return false;
  }
}

/* Whether sc is a sharp lobe: a microfacet closure whose distribution term float can't resolve
 * near its peak, but no delta. */
ccl_device_inline bool photon_closure_is_sharp(const ccl_private ShaderClosure *sc)
{
  if (!photon_closure_is_microfacet(sc)) {
    return false;
  }
  const ccl_private MicrofacetBsdf *bsdf = (const ccl_private MicrofacetBsdf *)sc;
  return (bsdf->alpha_x * bsdf->alpha_y < PHOTON_SHARP_ALPHA_SQUARED) &&
         !alpha_is_almost_specular(bsdf->alpha_x, bsdf->alpha_y);
}

ccl_device_inline bool photon_shader_has_sharp(const ccl_private ShaderData *sd)
{
  for (int i = 0; i < sd->num_closure; i++) {
    if (photon_closure_is_sharp(&sd->closure[i])) {
      return true;
    }
  }
  return false;
}

/* The sharp lobes of a vertex shaded from the photon's side, by closure index, and a signature of
 * its closures (their number and types). The camera side's shading of the vertex can have another
 * roughness (a Layer Weight or Backfacing input, a stochastic texture lookup), so a lobe near the
 * threshold could be sharp on one side only and be estimated by both branches or by neither. So
 * where the camera side's shading has the same closures it skips the photon side's sharp lobes,
 * and every lobe is estimated once: by the photon's sharp samples or by the camera side's
 * evaluation (M4 core gate review m1, M3.T5). Where the closures differ (a mix weight that drops a
 * closure on one side, a closure beyond the 64 the mask holds) each side classifies its own, a
 * remainder of D21's class. */
struct PhotonSharpSet {
  uint64_t mask;
  uint signature;
};

ccl_device_inline uint photon_closure_signature(const ccl_private ShaderData *sd)
{
  uint h = uint(sd->num_closure);
  for (int i = 0; i < sd->num_closure; i++) {
    h = hash_uint2(h, uint(sd->closure[i].type));
  }
  return h;
}

ccl_device_inline PhotonSharpSet photon_sharp_set(const ccl_private ShaderData *sd)
{
  PhotonSharpSet set;
  set.mask = 0;
  for (int i = 0; i < min(sd->num_closure, 64); i++) {
    if (photon_closure_is_sharp(&sd->closure[i])) {
      set.mask |= uint64_t(1) << i;
    }
  }
  set.signature = photon_closure_signature(sd);
  return set;
}

/* Whether the camera side treats closure i of sd as a sharp lobe: as the photon's side does where
 * sd has the same closures (`same`: its signature is set's), else by its own shading. */
ccl_device_inline bool photon_camera_closure_is_sharp(const ccl_private ShaderData *sd,
                                                      const int i,
                                                      const PhotonSharpSet set,
                                                      const bool same)
{
  if (same && i < 64) {
    return (set.mask >> i) & uint64_t(1);
  }
  return photon_closure_is_sharp(&sd->closure[i]);
}

/* Sample the picked closure sc as surface_shader_bsdf_sample_closure() does: its direction wo, and
 * the value and pdf of all closures with multiple importance (Veach's one-sample model). With
 * sharp lobes among the closures (split_sharp, see the top), each closure's light is estimated
 * once: a delta or a sharp lobe by its own sample, its value alone over its pick probability times
 * its pdf, the other closures with multiple importance among the closures that aren't sharp lobes
 * (their value then comes from the camera side, which leaves the sharp lobes out too). Every pdf
 * here is from the photon's side.
 *
 * A picked microfacet closure that is neither a delta nor sharp gets its weight from the camera
 * side's evaluation, so its own pdf is taken from evaluation too, as the other closures' are. The
 * sample's pdf has D from the sampled half vector, evaluation from the half vector of the two
 * directions, and in float the two differ systematically by about 1e-7 / alpha^2 (0.08% at
 * roughness 0.1 and 0.02% at 0.15 in a float model of it; the GPU's error at 0.1 was three times
 * that). From evaluation both sides compute D alike, at reflection from the same bits
 * (H = wi + wo); the pdf is the same function either way. */
ccl_device int photon_bsdf_sample_closure(KernelGlobals kg,
                                          ccl_private ShaderData *sd,
                                          const ccl_private ShaderClosure *sc,
                                          const float3 rand_bsdf,
                                          const bool split_sharp,
                                          ccl_private BsdfEval *r_eval,
                                          ccl_private float3 *wo,
                                          ccl_private float *pdf,
                                          ccl_private float2 *sampled_roughness,
                                          ccl_private float *eta)
{
  Spectrum eval = zero_spectrum();
  *pdf = 0.0f;
  const int label = bsdf_sample(kg, sd, sc, rand_bsdf, &eval, wo, pdf, sampled_roughness, eta);
  if (*pdf == 0.0f) {
    bsdf_eval_init(r_eval, zero_spectrum());
    return label;
  }
  bsdf_eval_init(r_eval, sc, *wo, eval * sc->weight);
  if (!(label & LABEL_SINGULAR) && photon_closure_is_microfacet(sc) &&
      !photon_closure_is_sharp(sc))
  {
    float eval_pdf = 0.0f;
    bsdf_eval(kg, sd, sc, *wo, &eval_pdf);
    if (eval_pdf > 0.0f) {
      *pdf = eval_pdf;
    }
  }

  if (!split_sharp) {
    /* As surface_shader_bsdf_sample_closure(). */
    if (sd->num_closure > 1) {
      const float weight = *pdf * sc->sample_weight;
      float avg_roughness_squared = 0.0f;
      *pdf = _surface_shader_bsdf_eval_mis(kg,
                                           sd,
                                           *wo,
                                           sc,
                                           r_eval,
                                           weight,
                                           sc->sample_weight,
                                           0,
                                           weight * bsdf_get_specular_roughness_squared(sc),
                                           avg_roughness_squared);
    }
    return label;
  }

  const bool own = (label & LABEL_SINGULAR) || photon_closure_is_sharp(sc);
  float sum_pdf = *pdf * sc->sample_weight;
  float sum_sample_weight = sc->sample_weight;
  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *other = &sd->closure[i];
    if (other == sc || !CLOSURE_IS_BSDF_OR_BSSRDF(other->type)) {
      continue;
    }
    sum_sample_weight += other->sample_weight;
    if (own || !CLOSURE_IS_BSDF(other->type) || photon_closure_is_sharp(other)) {
      continue;
    }
    float other_pdf = 0.0f;
    bsdf_eval(kg, sd, other, *wo, &other_pdf);
    sum_pdf += other_pdf * other->sample_weight;
  }
  *pdf = (sum_sample_weight > 0.0f) ? sum_pdf / sum_sample_weight : 0.0f;
  return label;
}

/* A sharp lobe whose roughness depends on the side (M3.GF, gate review A's option (a) for
 * sharpback): the photon picked closure `index` of its shading, a sharp lobe there, which the trace
 * weights by its own sample as a delta. Shaded from the camera side (camera_ray), the vertex can
 * have the same closures (`signature`, PhotonSharpSet) with that one not sharp: a Backfacing or
 * Layer Weight input moved its roughness across the sharp bound. Then the camera side's value of
 * that closure toward wi over the photon's own sample pdf, f_cam(wi, D) |D.Ng| / (|wi.Ng| pdf), as
 * at a vertex without sharp lobes, weights it instead of the photon's lobe; the photon's sample
 * still decides where the light goes, and since the camera side skips that closure at the other
 * samples (photon_camera_side_eval()) its light is estimated once. Returns false where the
 * photon's weight stays (the closures differ, or that closure is sharp on the camera side too);
 * either way sd is left shaded from the camera side. r_rough: that closure is a rough reflection
 * lobe, which the cut keeps (photon_cut_keeps_rough()). The reverse case (the camera side's lobe
 * sharp, the photon's not) stays: the camera side evaluates its sharp lobe with float's error in
 * D (see the top), a documented limit. Out of line (ccl_photon_outline): at sharp vertices only. */
ccl_photon_outline bool photon_sharp_camera_weight(KernelGlobals kg,
                                                   IntegratorState state,
                                                   ccl_private ShaderData *sd,
                                                   const ccl_private Ray *camera_ray,
                                                   const ccl_private Intersection *isect,
                                                   const float rand_wavelength,
                                                   const float2 pixel,
                                                   const int index,
                                                   const uint signature,
                                                   const float3 wi,
                                                   const float3 D,
                                                   const float pdf,
                                                   ccl_private Spectrum *r_weight,
                                                   ccl_private bool *r_rough)
{
  photon_shade(kg, state, sd, camera_ray, isect, rand_wavelength, false, pixel);
  if (index < 0 || index >= sd->num_closure || photon_closure_signature(sd) != signature) {
    return false;
  }
  const ccl_private ShaderClosure *sc = &sd->closure[index];
  if (!CLOSURE_IS_BSDF(sc->type) || photon_closure_is_sharp(sc)) {
    return false;
  }
  float eval_pdf = 0.0f;
  const Spectrum eval = bsdf_eval(kg, sd, sc, wi, &eval_pdf);
  const float cos_wi = fabsf(dot(wi, sd->Ng));
  const float factor = (cos_wi > 1e-8f && pdf > 0.0f) ? fabsf(dot(D, sd->Ng)) / (cos_wi * pdf) :
                                                        0.0f;
  *r_weight = (eval_pdf != 0.0f) ? eval * sc->weight * factor : zero_spectrum();
  *r_rough = photon_closure_is_rough(kg, sc) && !CLOSURE_IS_GLASS(sc->type);
  return true;
}

/* What a camera path arriving at sd (shaded from its side) takes toward the light side wi. For a
 * transparent sample, the sum of the transparent closures: their delta goes straight through. For
 * other samples, the BSDF closures evaluated toward wi, each with the cosine to its own normal, as
 * _surface_shader_bsdf_eval_mis() accumulates them, without the sharp lobes of `sharp_set` if
 * skip_sharp (their light comes from the photon's sharp samples, PhotonSharpSet). Singular
 * closures evaluate to zero here. */
ccl_device_inline Spectrum photon_camera_side_eval(KernelGlobals kg,
                                                   ccl_private ShaderData *sd,
                                                   const float3 wi,
                                                   const bool transparent,
                                                   const bool skip_sharp,
                                                   const PhotonSharpSet sharp_set)
{
  Spectrum eval = zero_spectrum();
  const bool same = skip_sharp && photon_closure_signature(sd) == sharp_set.signature;
  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];
    if (transparent) {
      if (CLOSURE_IS_BSDF_TRANSPARENT(sc->type)) {
        eval += sc->weight;
      }
      continue;
    }
    if (!CLOSURE_IS_BSDF(sc->type) ||
        (skip_sharp && photon_camera_closure_is_sharp(sd, i, sharp_set, same)))
    {
      continue;
    }
    float pdf = 0.0f;
    const Spectrum eval_i = bsdf_eval(kg, sd, sc, wi, &pdf);
    if (pdf != 0.0f) {
      eval += eval_i * sc->weight;
    }
  }
  return eval;
}

/* The share of a camera path's closure sampling at sd toward the light side wi that makes a glossy
 * or transmission ray: the pdf of the closures that aren't sampled as diffuse over the pdf of all.
 * After such a bounce the path's next surface is shaded without the caustics cut. Transparent
 * closures and ray portals keep the ray's type and don't count; a singular closure can't sample
 * wi. With the roughness threshold (M3.T8) a rough reflection lobe counts as diffuse: a camera
 * path that bounces off it toward wi is cut at its next surface (PATH_RAY_PHOTON_CUT); out of line
 * (ccl_photon_outline), photon_camera_side_glossy_share() calls it. */
ccl_photon_outline float photon_camera_side_glossy_share_rough(KernelGlobals kg,
                                                               ccl_private ShaderData *sd,
                                                               const float3 wi)
{
  /* Most closure sets are all diffuse, or have nothing diffuse: no evaluation. */
  bool any_diffuse = false;
  bool any_glossy = false;
  for (int i = 0; i < sd->num_closure; i++) {
    const ClosureType type = sd->closure[i].type;
    if (CLOSURE_IS_BSDF(type) && !CLOSURE_IS_BSDF_SINGULAR(type)) {
      if (photon_closure_is_diffuse(type) || photon_rough_toward(kg, sd, &sd->closure[i], wi)) {
        any_diffuse = true;
      }
      else {
        any_glossy = true;
      }
    }
  }
  if (!any_glossy) {
    return 0.0f;
  }
  if (!any_diffuse) {
    return 1.0f;
  }
  float pdf_all = 0.0f;
  float pdf_glossy = 0.0f;
  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];
    if (!CLOSURE_IS_BSDF(sc->type) || CLOSURE_IS_BSDF_SINGULAR(sc->type)) {
      continue;
    }
    float pdf = 0.0f;
    bsdf_eval(kg, sd, sc, wi, &pdf);
    pdf_all += pdf * sc->sample_weight;
    if (!photon_closure_is_diffuse(sc->type) && !photon_rough_toward(kg, sd, sc, wi)) {
      pdf_glossy += pdf * sc->sample_weight;
    }
  }
  return (pdf_all > 0.0f) ? pdf_glossy / pdf_all : 0.0f;
}

ccl_device float photon_camera_side_glossy_share(KernelGlobals kg,
                                                 ccl_private ShaderData *sd,
                                                 const float3 wi)
{
  if (kernel_data.integrator.photon_rough_threshold > 0.0f) {
    return photon_camera_side_glossy_share_rough(kg, sd, wi);
  }
  /* Most closure sets are all diffuse, or have nothing diffuse: no evaluation. */
  bool any_diffuse = false;
  bool any_glossy = false;
  for (int i = 0; i < sd->num_closure; i++) {
    const ClosureType type = sd->closure[i].type;
    if (CLOSURE_IS_BSDF(type) && !CLOSURE_IS_BSDF_SINGULAR(type)) {
      if (photon_closure_is_diffuse(type)) {
        any_diffuse = true;
      }
      else {
        any_glossy = true;
      }
    }
  }
  if (!any_glossy) {
    return 0.0f;
  }
  if (!any_diffuse) {
    return 1.0f;
  }
  float pdf_all = 0.0f;
  float pdf_glossy = 0.0f;
  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];
    if (!CLOSURE_IS_BSDF(sc->type) || CLOSURE_IS_BSDF_SINGULAR(sc->type)) {
      continue;
    }
    float pdf = 0.0f;
    bsdf_eval(kg, sd, sc, wi, &pdf);
    pdf_all += pdf * sc->sample_weight;
    if (!photon_closure_is_diffuse(sc->type)) {
      pdf_glossy += pdf * sc->sample_weight;
    }
  }
  return (pdf_all > 0.0f) ? pdf_glossy / pdf_all : 0.0f;
}

static_assert(CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID < 64, "closure types must fit in 64 bits");

/* The BSDF and BSSRDF closure types present in sd, one bit per type. */
ccl_device_inline uint64_t photon_closure_types(const ccl_private ShaderData *sd)
{
  uint64_t types = 0;
  for (int i = 0; i < sd->num_closure; i++) {
    const ClosureType type = sd->closure[i].type;
    if (CLOSURE_IS_BSDF_OR_BSSRDF(type)) {
      types |= uint64_t(1) << type;
    }
  }
  return types;
}

/* The summed weight and sample weight of sd's closures that are the same delta as `picked`, a
 * singular closure: of its type, with its normal and, for microfacet closures, its roughness,
 * Fresnel model and, where they use it, its IOR (reflection() leaves it unset). They send the same
 * light the same way and differ by the weight only, so the kept share of that light is the ratio
 * of the kept and the full sums. Other closures of the type (rough ones, or a smooth dielectric
 * next to OSL's reflection(), which has no Fresnel) are other light paths. */
ccl_device_inline Spectrum photon_closure_delta_weight(const ccl_private ShaderData *sd,
                                                       const ccl_private ShaderClosure *picked,
                                                       ccl_private float *sample_weight)
{
  Spectrum weight = zero_spectrum();
  *sample_weight = 0.0f;
  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];
    if (sc->type != picked->type || !isequal(sc->N, picked->N)) {
      continue;
    }
    if (CLOSURE_IS_BSDF_MICROFACET(sc->type)) {
      /* The IOR stands for the whole Fresnel model; its data (f0, tint, colour, thin film) isn't
       * compared. Only closures with the picked lobe's alphas are summed, a delta's or a sharp
       * lobe's: SVM's cut drops every such closure (with the roughness threshold, M3.T8, it keeps
       * rough ones only, which never match a picked delta or sharp lobe), so that is exact while
       * only Fresnel-NONE closures can be kept in part (OSL's singular closures). Revisit with
       * nested dielectrics (decision 7), if a cut ever keeps closures with Fresnel data. */
      const ccl_private MicrofacetBsdf *a = (const ccl_private MicrofacetBsdf *)sc;
      const ccl_private MicrofacetBsdf *b = (const ccl_private MicrofacetBsdf *)picked;
      if (a->alpha_x != b->alpha_x || a->alpha_y != b->alpha_y ||
          a->fresnel_type != b->fresnel_type ||
          ((a->fresnel_type != MicrofacetFresnel::NONE || CLOSURE_IS_REFRACTION(sc->type) ||
            CLOSURE_IS_GLASS(sc->type)) &&
           a->ior != b->ior))
      {
        continue;
      }
    }
    weight += sc->weight;
    *sample_weight += sc->sample_weight;
  }
  return weight;
}

/* Whether the kept closures include a type that the full ones don't have. The cut only drops and
 * re-weights closures, so this is a shader that depends on the ray type (see the limit at the
 * top), e.g. Transparent for diffuse rays and Glass otherwise. A camera's diffuse ray then sees
 * the kept closures with or without the cut, so the vertex leaves no light to the photons: kept
 * follows full there. Dividing the kept lobes by the full pdf would have no bound either. */
ccl_device_inline bool photon_kept_has_other_closures(const uint64_t full_types,
                                                      const uint64_t kept_types)
{
  return (kept_types & ~full_types) != 0;
}

/* Whether shading sd with the cut can give other closures than sd has without it. The cut drops
 * glossy, transmission and coat closures, and only then re-weights what Principled layers under
 * them. Smooth thin glass is a Transparent closure with and without the cut (see the top), so
 * Transparent alone would need no second shading; it is still counted, for an OSL shader that is
 * Transparent only for some ray types (raytype()), which doesn't flag the shader. A Light Path
 * node can change the closures in any way. Without any of these, the kept closures are the full
 * ones and need no shading. */
ccl_device_inline bool photon_cut_can_change(const ccl_private ShaderData *sd)
{
  if (sd->shader_flag & SD_HAS_LIGHT_PATH_NODE) {
    return true;
  }
  for (int i = 0; i < sd->num_closure; i++) {
    const ClosureType type = sd->closure[i].type;
    if (CLOSURE_IS_BSDF(type) && !photon_closure_is_diffuse(type)) {
      return true;
    }
  }
  return false;
}

/* With the roughness threshold (M3.T8): whether the cut keeps sd's closures as they are although
 * photon_cut_can_change() says it could change them: no Light Path node, and every closure that
 * isn't diffuse is a rough reflection-only lobe, which the cut keeps (a rough glass closure loses
 * its refraction). Out of line (ccl_photon_outline), so the photon trace compiles as before
 * without the threshold. */
ccl_photon_outline bool photon_cut_keeps_rough(KernelGlobals kg, const ccl_private ShaderData *sd)
{
  if (sd->shader_flag & SD_HAS_LIGHT_PATH_NODE) {
    return false;
  }
  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];
    if (CLOSURE_IS_BSDF(sc->type) && !photon_closure_is_diffuse(sc->type) &&
        !(photon_closure_is_rough(kg, sc) && !CLOSURE_IS_GLASS(sc->type)))
    {
      return false;
    }
  }
  return true;
}

/* A Light Path node can weight a closure type more for a camera's diffuse ray (the kept shading)
 * than for other rays (the full one). The photon samples the full closures, so a kept weight far
 * above the full one makes the kept throughput heavy-tailed: negative blotches in the caustic.
 * Where a closure type's kept sample weight exceeds the full one by more than this factor, kept
 * follows full for that type, as for closure types that only the kept shading has.
 * Not covered (M3.5.GF, gate review A-n2): the path's end tests (the finite check, the stop where
 * throughput and throughput_kept are both zero, the roulette's survival from them) don't look at
 * throughput_cont. A path whose full and kept throughputs are 0 while cont isn't (K(y) nonzero
 * where F(y) is zero for the sampled direction, only with such Light Path tricks) ends before
 * storing its direct part (-cont), which a later rough lobe's share would owe. Negligible. */
#define PHOTON_LIGHT_PATH_MAX_KEPT_RATIO 4.0f

/* Closure types summed separately; further types share the last entry, which is never capped. */
#define PHOTON_MAX_CLOSURE_TYPES 8

/* photon_camera_side_eval() per closure type. */
struct PhotonClosureSums {
  int num_types;
  /* The kinds of camera ray that can carry the light toward wi (PhotonRayKind): the BSDF-sampled
   * part of a closure counts in pdf_visible only if its sample's kind is among them, and on the
   * light side, light sampling's part only with PHOTON_KIND_SHADOW. */
  uint kinds;
  ClosureType type[PHOTON_MAX_CLOSURE_TYPES];
  /* Sample weights of the BSDF and BSSRDF closures of the type. */
  float sample_weight[PHOTON_MAX_CLOSURE_TYPES];
  /* What the closures of the type contribute to photon_camera_side_eval(). */
  Spectrum eval[PHOTON_MAX_CLOSURE_TYPES];
  /* For photon_closure_sums_light_eval(): the part of eval that light sampling sees, the BSDF
   * pdfs toward wi times the sample weights, and the part of those whose samples see the light. */
  Spectrum eval_nee[PHOTON_MAX_CLOSURE_TYPES];
  float pdf[PHOTON_MAX_CLOSURE_TYPES];
  float pdf_visible[PHOTON_MAX_CLOSURE_TYPES];
};

ccl_device_inline int photon_closure_sums_entry(ccl_private PhotonClosureSums *sums,
                                                const ClosureType type)
{
  for (int i = 0; i < sums->num_types; i++) {
    if (sums->type[i] == type) {
      return i;
    }
  }
  if (sums->num_types < PHOTON_MAX_CLOSURE_TYPES) {
    const int i = sums->num_types++;
    sums->type[i] = type;
    sums->sample_weight[i] = 0.0f;
    sums->eval[i] = zero_spectrum();
    sums->eval_nee[i] = zero_spectrum();
    sums->pdf[i] = 0.0f;
    sums->pdf_visible[i] = 0.0f;
    return i;
  }
  /* Out of entries: the last one takes the remaining types, marked as no single type. */
  sums->type[PHOTON_MAX_CLOSURE_TYPES - 1] = CLOSURE_NONE_ID;
  return PHOTON_MAX_CLOSURE_TYPES - 1;
}

/* The kinds of camera ray that can carry a photon's light along its current segment, read
 * backwards (see "Object ray visibility" at the top): the ray of a diffuse reflection, a glossy
 * reflection (mirrors included) or any transmission, on the light segment light sampling's shadow
 * ray, and with Volume Caustics the ray of a volume scatter (V, not among the bounce kinds, which
 * surface closures make). */
enum PhotonRayKind {
  PHOTON_KIND_DIFFUSE = (1 << 0),
  PHOTON_KIND_GLOSSY = (1 << 1),
  PHOTON_KIND_TRANSMIT = (1 << 2),
  PHOTON_KIND_SHADOW = (1 << 3),
  PHOTON_KIND_VOLUME = (1 << 4),

  PHOTON_KINDS_BOUNCE = (PHOTON_KIND_DIFFUSE | PHOTON_KIND_GLOSSY | PHOTON_KIND_TRANSMIT),
  PHOTON_KINDS_ALL = (PHOTON_KINDS_BOUNCE | PHOTON_KIND_SHADOW),
};

/* PHOTON_KIND_VOLUME with Volume Caustics, else no kind: without it photons never scatter in a
 * volume and no camera path gathers after a volume scatter, so Volume Scatter visibility must
 * change nothing that photons do. */
ccl_device_inline uint photon_kind_volume(KernelGlobals kg)
{
  return (kernel_data.integrator.use_photon_caustics & PHOTON_CAUSTICS_KERNEL_USE_VOLUME) ?
             uint(PHOTON_KIND_VOLUME) :
             0u;
}

/* The visibility bits that photons trace with: every bit a kind tests, and the camera's, so that
 * receivers visible only to the camera are found. Without the opaque shadow bit, which makes
 * BVH2 and OptiX traversal stop at the first hit; objects set it together with the transparent
 * one. */
#define PHOTON_TRACE_VISIBILITY \
  (PATH_RAY_VISIBILITY_CAMERA | PATH_RAY_VISIBILITY_DIFFUSE | PATH_RAY_VISIBILITY_GLOSSY | \
   PATH_RAY_VISIBILITY_TRANSMIT | PATH_RAY_VISIBILITY_SHADOW_TRANSPARENT)

/* Photons are stored only on objects that some camera ray can reach. */
#define PHOTON_RECEIVER_VISIBILITY \
  (PATH_RAY_VISIBILITY_CAMERA | PATH_RAY_VISIBILITY_DIFFUSE | PATH_RAY_VISIBILITY_GLOSSY | \
   PATH_RAY_VISIBILITY_TRANSMIT | PATH_RAY_VISIBILITY_VOLUME_SCATTER)

/* The kind of the ray a camera path's bounce with this label makes, as path_state_next() and
 * path_state_ray_visibility() set it: a transmission ray tests only Transmission visibility, a
 * singular reflection is a glossy ray. */
ccl_device_inline uint photon_label_kind(const int label)
{
  if (!(label & LABEL_REFLECT)) {
    return PHOTON_KIND_TRANSMIT;
  }
  return (label & LABEL_DIFFUSE) ? PHOTON_KIND_DIFFUSE : PHOTON_KIND_GLOSSY;
}

/* The kinds among D, G, T and V whose rays see the object. */
ccl_device_inline uint photon_bounce_kinds_seeing(KernelGlobals kg, const int object)
{
  const uint visibility = kernel_data_fetch(objects, object).visibility;
  uint kinds = 0;
  if (visibility & PATH_RAY_VISIBILITY_DIFFUSE) {
    kinds |= PHOTON_KIND_DIFFUSE;
  }
  if (visibility & PATH_RAY_VISIBILITY_GLOSSY) {
    kinds |= PHOTON_KIND_GLOSSY;
  }
  if (visibility & PATH_RAY_VISIBILITY_TRANSMIT) {
    kinds |= PHOTON_KIND_TRANSMIT;
  }
  if (visibility & PATH_RAY_VISIBILITY_VOLUME_SCATTER) {
    kinds |= photon_kind_volume(kg);
  }
  return kinds;
}

/* Whether the light has shadow linking, as lights_intersect_impl() tests it. */
ccl_device_inline bool photon_light_is_shadow_linked(KernelGlobals kg, const int light_object)
{
#ifdef __SHADOW_LINKING__
  return (kernel_data.kernel_features & KERNEL_FEATURE_SHADOW_LINKING) &&
         kernel_data_fetch(objects, light_object).shadow_set_membership != LIGHT_LINK_MASK_ALL;
#else
  (void)kg;
  (void)light_object;
  return false;
#endif
}

/* The kinds whose rays toward the light see the object (with shader `shader`) on the photon's
 * light segment. A shadow ray sees it if it is visible to shadow rays and shadow linking doesn't
 * skip it for this light (intersection_skip_shadow_link()); light sampling's shadow ray only if
 * the light casts shadows (shadow_ray_setup()). A BSDF-sampled ray sees it by its own visibility
 * bit, except for a shadow-linked light: stock then skips the light on that ray and traces a
 * dedicated shadow ray to it instead (shadow_linking_intersect()), which finds the light only in
 * front of the first opaque object of the default blocker set that the ray sees, and which is
 * blocked as light sampling's, Cast Shadow off or not (shadow_linking_shade()). */
ccl_device_inline uint photon_light_segment_kinds_seeing(KernelGlobals kg,
                                                         const ccl_private PhotonLight *light,
                                                         const int object,
                                                         const int shader)
{
  RaySelfPrimitives self;
  self.object = OBJECT_NONE;
  self.prim = PRIM_NONE;
  self.light_object = light->object;
  self.light_prim = PRIM_NONE;
  const bool shadow_sees = (kernel_data_fetch(objects, object).visibility &
                            PATH_RAY_VISIBILITY_SHADOW) &&
                           !intersection_skip_shadow_link(kg, self, object);
  uint kinds = photon_bounce_kinds_seeing(kg, object);
#ifdef __SHADOW_LINKING__
  if (light->shadow_linked) {
    const int shader_flags = kernel_data_fetch(shaders, (shader & SHADER_MASK)).flags;
    const bool ends_search = !(shader_flags & (SD_HAS_ONLY_VOLUME | SD_HAS_TRANSPARENT_SHADOW)) &&
                             kernel_data_fetch(objects, object).blocker_shadow_set == 0;
    kinds = shadow_sees ? (uint(PHOTON_KINDS_BOUNCE) | photon_kind_volume(kg)) :
                          (ends_search ? kinds : 0u);
  }
#else
  (void)shader;
#endif
  if (shadow_sees && (light->shader_flags & SHADER_CAST_SHADOW)) {
    kinds |= PHOTON_KIND_SHADOW;
  }
  return kinds;
}

/* The light ray visibility flags that change what a camera path gets from a light. */
#define PHOTON_LIGHT_EXCLUDE \
  (SHADER_EXCLUDE_DIFFUSE | SHADER_EXCLUDE_GLOSSY | SHADER_EXCLUDE_TRANSMIT)

/* Whether a BSDF-sampled camera ray with this label sees a light with these shader flags: the ray
 * type as path_state_next() sets it, tested as integrate_light_forward() does. */
ccl_device_inline bool photon_label_sees_light(const int light_shader_flags, const int label)
{
  PathRayVisibility visibility = PATH_RAY_VISIBILITY_NONE;
  uint32_t path_flag = PATH_RAY_FLAG_NONE;
  if (label & LABEL_REFLECT) {
    path_flag |= PATH_RAY_REFLECT;
  }
  else {
    visibility |= PATH_RAY_VISIBILITY_TRANSMIT;
  }
  /* Glossy and singular samples are both glossy rays. */
  visibility |= (label & LABEL_DIFFUSE) ? PATH_RAY_VISIBILITY_DIFFUSE : PATH_RAY_VISIBILITY_GLOSSY;
  return is_light_shader_visible_to_path(light_shader_flags, visibility, path_flag);
}

/* Which BSDF closures photon_camera_side_sums() evaluates. Sample weights count for all of them,
 * as the camera path's pdf has them. */
enum PhotonSharpFilter {
  PHOTON_SHARP_ALL = 0,
  /* Leave the sharp lobes out: their light comes from the photon's sharp samples. */
  PHOTON_SHARP_SKIP,
  /* Only the sharp lobes of one closure type. */
  PHOTON_SHARP_ONLY,
};

/* Sums for the camera side of sd toward wi. With light ray visibility flags, also the parts that
 * light sampling and BSDF sampling see of that light (photon_closure_sums_light_eval()). With
 * fewer kinds than PHOTON_KINDS_BOUNCE, pdf_visible counts only the samples of those kinds. A
 * BSDF-sampled ray hits a mesh emitter if its kind sees the emitter's object, which the kinds of
 * the light segment already say, so the light's own test (photon_label_sees_light()) is left out
 * for it. `filter` and `filter_type` select the closures evaluated (PhotonSharpFilter), the sharp
 * lobes being those of `sharp_set` (photon_camera_closure_is_sharp()). */
ccl_device void photon_camera_side_sums(KernelGlobals kg,
                                        ccl_private ShaderData *sd,
                                        const float3 wi,
                                        const bool transparent,
                                        const int light_shader_flags,
                                        const bool light_is_mesh,
                                        const uint kinds,
                                        const PhotonSharpFilter filter,
                                        const ClosureType filter_type,
                                        const PhotonSharpSet sharp_set,
                                        ccl_private PhotonClosureSums *sums)
{
  const bool light_excludes = (light_shader_flags & PHOTON_LIGHT_EXCLUDE);
  const bool all_kinds = (kinds & PHOTON_KINDS_BOUNCE) == PHOTON_KINDS_BOUNCE;
  const bool same_closures = filter != PHOTON_SHARP_ALL &&
                             photon_closure_signature(sd) == sharp_set.signature;
  sums->num_types = 0;
  sums->kinds = kinds;
  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];
    if (!CLOSURE_IS_BSDF_OR_BSSRDF(sc->type)) {
      continue;
    }
    const int entry = photon_closure_sums_entry(sums, sc->type);
    sums->sample_weight[entry] += sc->sample_weight;
    if (transparent) {
      if (CLOSURE_IS_BSDF_TRANSPARENT(sc->type)) {
        sums->eval[entry] += sc->weight;
      }
      continue;
    }
    if (!CLOSURE_IS_BSDF(sc->type)) {
      continue;
    }
    if (filter != PHOTON_SHARP_ALL) {
      const bool sharp = photon_camera_closure_is_sharp(sd, i, sharp_set, same_closures);
      if ((filter == PHOTON_SHARP_SKIP) ? sharp : (!sharp || sc->type != filter_type)) {
        continue;
      }
    }
    float pdf = 0.0f;
    const Spectrum eval_i = bsdf_eval(kg, sd, sc, wi, &pdf);
    if (pdf == 0.0f) {
      continue;
    }
    const Spectrum contribution = eval_i * sc->weight;
    const float pdf_weighted = pdf * sc->sample_weight;
    sums->eval[entry] += contribution;
    sums->pdf[entry] += pdf_weighted;
    if (!light_excludes && all_kinds) {
      sums->eval_nee[entry] += contribution;
      sums->pdf_visible[entry] += pdf_weighted;
      continue;
    }
    if (!_surface_shader_exclude(sc->type, light_shader_flags)) {
      sums->eval_nee[entry] += contribution;
    }
    const int label = bsdf_label(kg, sc, wi);
    if ((photon_label_kind(label) & kinds) &&
        (light_is_mesh || photon_label_sees_light(light_shader_flags, label)))
    {
      sums->pdf_visible[entry] += pdf_weighted;
    }
  }
}

/* Kept follows full for the closure types whose kept sample weight exceeds the full one by more
 * than PHOTON_LIGHT_PATH_MAX_KEPT_RATIO. */
ccl_device_inline void photon_closure_sums_cap(ccl_private PhotonClosureSums *kept,
                                               const ccl_private PhotonClosureSums *full)
{
  for (int k = 0; k < kept->num_types; k++) {
    if (kept->type[k] == CLOSURE_NONE_ID) {
      continue;
    }
    for (int f = 0; f < full->num_types; f++) {
      if (full->type[f] != kept->type[k]) {
        continue;
      }
      if (kept->sample_weight[k] > PHOTON_LIGHT_PATH_MAX_KEPT_RATIO * full->sample_weight[f]) {
        kept->sample_weight[k] = full->sample_weight[f];
        kept->eval[k] = full->eval[f];
        kept->eval_nee[k] = full->eval_nee[f];
        kept->pdf[k] = full->pdf[f];
        kept->pdf_visible[k] = full->pdf_visible[f];
      }
      break;
    }
  }
}

ccl_device_inline Spectrum photon_closure_sums_eval(const ccl_private PhotonClosureSums *sums)
{
  Spectrum eval = zero_spectrum();
  for (int i = 0; i < sums->num_types; i++) {
    eval += sums->eval[i];
  }
  return eval;
}

/* Connect the photon's first scattering vertex P to its light, as a camera path at P does. Returns
 * the distance t to the light along -D (FLT_MAX for a sun), and evaluates into `eval` what the
 * photon's power at emission left out: a shader that isn't constant, with the distance t as camera
 * paths at P see it, and for Soft Falloff the whole light, after checking that the photon's line
 * crosses the disk a camera path at P sees (point_light_intersect()). Returns false if camera
 * paths at P don't see the light along the line. */
ccl_device bool photon_light_connect(KernelGlobals kg,
                                     IntegratorState state,
                                     const ccl_private PhotonLight *light,
                                     const float3 P,
                                     ccl_private Spectrum *eval,
                                     ccl_private float *t)
{
  if (!light->soft_falloff) {
    *eval = one_spectrum();
    *t = light->is_distant ? FLT_MAX : dot(P - light->P, light->D);
    if (!light->shader_at_vertex) {
      return true;
    }
    if (light->is_mesh) {
      *eval = photon_mesh_light_shader_eval(kg, state, light, P, *t);
      return !is_zero(*eval);
    }
    if (photon_light_sample_shader_eval_forward(
            kg, state, light->id, P, -light->D, *t, light->time, *eval) != SHADER_EVAL_OK)
    {
      /* SHADER_EVAL_CACHE_MISS, which never happens on CPU. On GPU the photon must be retried
       * after the cache is filled, never dropped: dropping it loses caustic light (M4). */
      return false;
    }
    return !is_zero(*eval);
  }

  const ccl_global KernelLight *klight = &kernel_data_fetch(lights, light->id);
  Ray camera_ray ccl_optional_struct_init;
  photon_emit_ray(&camera_ray, P, -light->D, light->time);
  float t_light = 0.0f;
  const bool hit = (klight->type == LIGHT_SPOT) ?
                       spot_light_intersect(klight, &camera_ray, &t_light) :
                       point_light_intersect(klight, &camera_ray, &t_light);
  if (!hit) {
    return false;
  }

  const Intersection isect = photon_light_isect(light->id, klight->object_id, t_light);
  const LightEval light_eval = light_eval_from_intersection(
      kg, &isect, P, -light->D, light->D, PATH_RAY_FLAG_NONE);
  if (light_eval.eval_fac == 0.0f) {
    return false;
  }
  Spectrum emission;
  if (photon_light_sample_shader_eval_forward(
          kg, state, light->id, P, -light->D, t_light, camera_ray.time, emission) !=
      SHADER_EVAL_OK)
  {
    /* SHADER_EVAL_CACHE_MISS: on GPU retry, never drop (see above). */
    return false;
  }
  *eval = emission * light_eval.eval_fac;
  *t = t_light;
  return !is_zero(*eval);
}

/* Whether a camera path that samples a delta closure (mirror, smooth refraction) with this label
 * at the photon's first scattering vertex reaches the light. Light sampling can't evaluate a
 * delta, so only the BSDF-sampled ray can: it hits only lights with Multiple Importance on, and
 * only if the light is visible to its ray type. A delta light can't be hit at all: photons still
 * give its caustics, the limit of a small light. A ray hits a mesh emitter whatever its Emission
 * Sampling, if the ray's kind sees the emitter's object: the trace has tested that kind against
 * the kinds of the light segment. */
ccl_device_inline bool photon_light_reached_by_delta(const ccl_private PhotonLight *light,
                                                     const int label)
{
  if (light->is_mesh) {
    return true;
  }
  if (light->is_world) {
    /* A ray that leaves the scene gets the world's light with or without a background light. */
    return photon_label_sees_light(light->shader_flags, label);
  }
  if (!light->is_delta && !(light->shader_flags & SHADER_USE_MIS)) {
    return false;
  }
  return photon_label_sees_light(light->shader_flags, label);
}

/* What a camera path at the photon's first scattering vertex sd gets from a light with ray
 * visibility flags along wi, the light being at distance t: photon_closure_sums_eval() for a light
 * without them. Light sampling sees the closures the light doesn't exclude
 * (_surface_shader_exclude()); a BSDF-sampled ray sees all closures, but only when its sample has
 * a ray type the light is visible to, and only for lights with Multiple Importance. The camera
 * path weights the two by multiple importance sampling, with its own BSDF pdf and the light's pdf
 * from this vertex. So the expected value at wi, as a factor on the light, is (1 - w) * eval_nee +
 * w * eval * pdf_visible / pdf, w being the BSDF hit's MIS weight.
 *
 * A mesh emitter is the same with the hit's weight as integrate_surface_emission() has it for the
 * triangle, if light sampling serves the side the photon left from. If not, there is no light
 * sampling and the hit has weight 1: eval * pdf_visible / pdf. */
ccl_device Spectrum photon_closure_sums_light_eval(KernelGlobals kg,
                                                   IntegratorState state,
                                                   const ccl_private ShaderData *sd,
                                                   const ccl_private PhotonClosureSums *sums,
                                                   const ccl_private PhotonLight *light,
                                                   const float3 wi,
                                                   const float t)
{
  Spectrum eval = zero_spectrum();
  Spectrum eval_nee = zero_spectrum();
  float pdf = 0.0f;
  float pdf_visible = 0.0f;
  float sample_weight = 0.0f;
  for (int i = 0; i < sums->num_types; i++) {
    eval += sums->eval[i];
    eval_nee += sums->eval_nee[i];
    pdf += sums->pdf[i];
    pdf_visible += sums->pdf_visible[i];
    sample_weight += sums->sample_weight[i];
  }
  if (!(sums->kinds & PHOTON_KIND_SHADOW)) {
    /* Light sampling's shadow ray is blocked (or the light casts no shadow ray through what it
     * passed: see photon_light_segment_kinds_seeing()). Its MIS weight still applies to the hit.
     */
    eval_nee = zero_spectrum();
  }
  if (light->is_world && light->object != OBJECT_NONE &&
      !light_link_object_match(kg, sd->object, light->object))
  {
    /* Light sampling here leaves the background light out (light_sample()); a ray that leaves the
     * scene still gets the world's light, with the same weight. */
    eval_nee = zero_spectrum();
  }
  if (light->via_portal) {
    /* Through a ray portal: hits only, with weight one, of a light that rays can hit. */
    if (!light->is_mesh && !light->is_world && !light->is_delta &&
        !(light->shader_flags & SHADER_USE_MIS))
    {
      return zero_spectrum();
    }
    return (pdf > 0.0f) ? eval * (pdf_visible / pdf) : zero_spectrum();
  }
  if ((light->is_mesh || light->is_world) && !(light->shader_flags & SHADER_USE_MIS)) {
    /* Only BSDF-sampled rays reach this side of the triangle, or a world without a background
     * light. */
    return (pdf > 0.0f) ? eval * (pdf_visible / pdf) : zero_spectrum();
  }
  if (!(light->shader_flags & SHADER_USE_MIS) || pdf == 0.0f || sample_weight == 0.0f) {
    /* Only light sampling reaches the light. */
    return eval_nee;
  }

  /* The camera path's state after sampling wi here, as integrate_surface_bsdf_bssrdf_bounce()
   * and path_state_next() leave it, for the forward MIS weight of hitting the light. */
  const uint32_t path_flag = (sd->runtime_flag & SR_BSDF_HAS_TRANSMISSION) ?
                                 PATH_RAY_MIS_HAD_TRANSMISSION :
                                 PATH_RAY_FLAG_NONE;
  INTEGRATOR_STATE_WRITE(state, path, mis_ray_pdf) = pdf / sample_weight;
  INTEGRATOR_STATE_WRITE(state, path, mis_origin_n) = sd->N;
#ifdef __LIGHT_TREE__
  /* Only present with the light tree (KERNEL_FEATURE_LIGHT_TREE), as in shade_volume.h. */
  if (kernel_data.integrator.use_light_tree) {
    INTEGRATOR_STATE_WRITE(state, ray, previous_dt) = 0.0f;
  }
#endif
#ifdef __LIGHT_LINKING__
  if (kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_LINKING) {
    INTEGRATOR_STATE_WRITE(state, path, mis_ray_object) = sd->object;
  }
#endif

  float mis_weight;
  if (light->is_world) {
    /* The weight of a ray from this vertex that leaves the scene, as integrate_background() gets
     * it: the background light's pdf as light sampling at this vertex has it (portals included,
     * which depend on the vertex), from the ray in the state. */
    INTEGRATOR_STATE_WRITE(state, ray, P) = sd->P;
    INTEGRATOR_STATE_WRITE(state, ray, D) = wi;
    mis_weight = light_sample_mis_weight_forward_background(
        kg, state, PATH_RAY_VISIBILITY_NONE, path_flag);
  }
  else if (light->is_mesh) {
    /* The weight of a ray from this vertex that hits the triangle, as
     * integrate_surface_emission() gets it: the triangle's pdf as light sampling at this vertex
     * has it, from the emitter's shader data and the ray's origin in the state. */
    INTEGRATOR_STATE_WRITE(state, ray, P) = sd->P;
    ShaderDataTinyStorage emission_sd_storage;
    ccl_private ShaderData *emission_sd = AS_SHADER_DATA(&emission_sd_storage);
    photon_mesh_light_setup(kg, light, sd->P, t, emission_sd);
    mis_weight = light_sample_mis_weight_forward_surface(
        kg, state, PATH_RAY_VISIBILITY_NONE, path_flag, emission_sd);
  }
  else {
    /* The light's pdf as light sampling at this vertex has it, as integrate_light_forward() and,
     * for a sun, integrate_sun_lights() get it (light_sample_mis_weight_forward_distant() is
     * light_sample_mis_weight_forward_lamp() from the ray's origin). */
    const ccl_global KernelLight *klight = &kernel_data_fetch(lights, light->id);
    if (klight->shader_id != klight->photon_shader_id) {
      /* A Caustics Only light (M3.T8-C): light sampling doesn't serve it (it is in neither the
       * light tree nor the distribution), so the hit has weight one, as through a portal. With
       * the light visible to every kind, this is the sum a light that camera paths see gives. */
      mis_weight = 1.0f;
    }
    else {
      LightEval light_eval;
      if (light->is_distant) {
        light_eval = sun_light_eval_from_intersection(klight, wi);
      }
      else {
        const Intersection isect = photon_light_isect(light->id, klight->object_id, t);
        light_eval = light_eval_from_intersection(kg, &isect, sd->P, wi, sd->N, path_flag);
      }
      mis_weight = light_sample_mis_weight_forward_lamp(kg,
                                                        state,
                                                        PATH_RAY_VISIBILITY_NONE,
                                                        path_flag,
                                                        klight->object_id,
                                                        light_eval.pdf,
                                                        sd->P);
    }
  }

  return eval_nee * (1.0f - mis_weight) + eval * (mis_weight * pdf_visible / pdf);
}

/* photon_closure_sums_light_eval() at the light side (light is not null). Elsewhere the plain sum,
 * or with fewer kinds than PHOTON_KINDS_BOUNCE the part of it that the camera path carries toward
 * wi: it picks a closure and samples a direction, and the ray's kind is that closure's label, so
 * of the sum f(wi) it carries the fraction of its pdf at wi that comes from samples of those
 * kinds. Transparent sums are passed with all kinds: that ray keeps its kind. */
ccl_device_inline Spectrum photon_closure_sums_total(KernelGlobals kg,
                                                     IntegratorState state,
                                                     const ccl_private ShaderData *sd,
                                                     const ccl_private PhotonClosureSums *sums,
                                                     const ccl_private PhotonLight *light,
                                                     const float3 wi,
                                                     const float t)
{
  if (light) {
    return photon_closure_sums_light_eval(kg, state, sd, sums, light, wi, t);
  }
  if ((sums->kinds & PHOTON_KINDS_BOUNCE) == PHOTON_KINDS_BOUNCE) {
    return photon_closure_sums_eval(sums);
  }
  Spectrum eval = zero_spectrum();
  float pdf = 0.0f;
  float pdf_visible = 0.0f;
  for (int i = 0; i < sums->num_types; i++) {
    eval += sums->eval[i];
    pdf += sums->pdf[i];
    pdf_visible += sums->pdf_visible[i];
  }
  return (pdf > 0.0f) ? eval * (pdf_visible / pdf) : zero_spectrum();
}

/* Whether sd lies on a photon caster: its object or its material is ticked (decision D25). */
ccl_device_inline bool photon_surface_is_caster(KernelGlobals kg, const ccl_private ShaderData *sd)
{
  return (sd->object_flag & SD_OBJECT_PHOTON_CASTER) ||
         (kernel_data_fetch(shaders, (sd->shader & SHADER_MASK)).photon_flags &
          PHOTON_SHADER_CASTER);
}

/* Whether a camera path with no bounces of its own at the receiver could use a photon with these
 * counts (photon_gather_bounces_allow()). B13 item 3: a rough glossy receiver can
 * still gather with no diffuse or transmission bounces left. Transparent bounces
 * are tested where they happen. */
template<bool extended>
ccl_device_inline bool photon_trace_bounces_allow(KernelGlobals kg,
                                                  const ccl_private PhotonLight *light,
                                                  const int diffuse,
                                                  const int glossy,
                                                  const int transmission,
                                                  const int volume,
                                                  const uint flags)
{
  const int bounce = 1 + diffuse + glossy + transmission + volume;
  const bool volume_receiver = (kernel_data.integrator.use_photon_caustics &
                                PHOTON_CAUSTICS_KERNEL_USE_VOLUME);
  return (photon_path_bounces_allow(kg, bounce, diffuse + 1, glossy, transmission, volume) ||
          photon_path_bounces_allow(kg, bounce, diffuse, glossy, transmission + 1, volume) ||
          (extended && kernel_data.integrator.photon_rough_threshold > 0.0f &&
           photon_path_bounces_allow(kg, bounce, diffuse, glossy + 1, transmission, volume)) ||
          (volume_receiver &&
           photon_path_bounces_allow(kg, bounce, diffuse, glossy, transmission, volume + 1))) &&
         photon_caustic_bounces_allow(kg, glossy, transmission) &&
         photon_light_bounces_allow(kg, light->id, bounce, flags);
}

/* Russian roulette on the relative throughputs, after the minimum number of bounces. The kept one
 * can be the larger (e.g. Principled's base under the cut), so both count. Returns false if the
 * photon ends here.
 *
 * The path goes on with probability min(1, max(T, T_kept) / ref) (M3.5.T0F). Survival equal to T
 * (ref 1) assumes that a typical record carries about the emitted power; behind dark glass every
 * record carries little, so the rule ended most caustic paths at the glass (Ola's perfume: 54.5% of
 * photon time) and multiplied the variance of those left by 1 / T, to save only (1 - T) of the rest
 * of a path. `ref` is the throughput from which a path always goes on: below it the same trade
 * holds, and a path has little left to give. Roulette changes noise and time, never a mean.
 *
 * Inside glass T is radiance throughput, divided by eta^2: about 0.44 in clear glass, whose photon
 * still carries all its power. A power form would need the path's eta^2, and it would act like
 * ref / 2.25 inside glass; ref 0.03 against 0.05 moved no row's median tile gain by more than 3%,
 * so T stays as it is.
 *
 * The cost of this rule on clear glass is a documented limit: paths that bounce on inside glass now
 * live to the bounce limit, and on OptiX a group of 32 paths waits for its longest, so the pane's
 * photon time grows x1.33 where its mean path grows x1.12. No fixed cap on survival cures it: every
 * capped bounce doubles a path's weight, without bound, and the bottle room's noise grew up to 25x. */
ccl_device_inline bool photon_russian_roulette(KernelGlobals kg,
                                               const ccl_private KernelPhotonEmit *emit,
                                               const uint photon_index,
                                               const int step,
                                               const int bounce,
                                               const float ref,
                                               ccl_private Spectrum *throughput,
                                               ccl_private Spectrum *throughput_kept,
                                               ccl_private Spectrum *throughput_uncut,
                                               ccl_private Spectrum *throughput_cont)
{
  if (bounce <= kernel_data.integrator.min_bounce) {
    return true;
  }
  const float continuation = fminf(
      fmaxf(reduce_max(fabs(*throughput)), reduce_max(fabs(*throughput_kept))) / ref, 1.0f);
  if (continuation <= 0.0f) {
    return false;
  }
  if (continuation < 1.0f) {
    const float rand_terminate = photon_rng_1D(
        emit, photon_index, photon_rng_bounce(step, PHOTON_RNG_TERMINATE));
    if (rand_terminate >= continuation) {
      return false;
    }
    *throughput /= continuation;
    *throughput_kept /= continuation;
    *throughput_uncut /= continuation;
    *throughput_cont /= continuation;
  }
  return true;
}

#ifdef __VOLUME__
/* The photon's volume stack is the shadow path's of the scratch state (on the CPU its own
 * member, on the GPU the shadow state of the same index), so that stock's shadow transmittance
 * reads and updates it as a shadow ray's. */
ccl_device_inline IntegratorShadowState photon_volume_state(IntegratorState state)
{
#  ifdef __KERNEL_GPU__
  return state;
#  else
  return &state->shadow;
#  endif
}

/* The photon's volume stack at its start point P, as a camera path's starts at the camera
 * (integrator_volume_stack_init()): the world's volume, and if the emitter may lie inside a
 * volume object (`inside_objects`, decided on the host by bounds, see
 * PhotonCausticsPass::update_lights()), the volume objects around P, found by stock's tracing.
 * Other emitters don't trace. */
/* B13 item 3: inline both volume helpers as in the original CPU trace. Otherwise
 * compiling two variants changes the rounding of photon power under Guiding. */
ccl_device_inline void photon_volume_stack_init(KernelGlobals kg,
                                                IntegratorState state,
                                                IntegratorShadowState shadow_state,
                                                const float3 P,
                                                const float time,
                                                const bool inside_objects)
{
  if (inside_objects) {
    Ray ray ccl_optional_struct_init;
    ray.P = P;
    ray.D = make_float3(0.0f, 0.0f, 1.0f);
    ray.tmin = 0.0f;
    ray.tmax = FLT_MAX;
    ray.time = time;
    ray.dP = differential_zero_compact();
    ray.dD = differential_zero_compact();
    integrator_state_write_ray(state, &ray);
    integrator_volume_stack_init(kg, state);
    integrator_state_copy_volume_stack_to_shadow(kg, shadow_state, state);
    return;
  }
  int index = 0;
  if (kernel_data.background.volume_shader != SHADER_NONE) {
    const VolumeStack world = {kernel_data.background.object_index,
                               kernel_data.background.volume_shader};
    integrator_state_write_shadow_volume_stack(shadow_state, index++, world);
  }
  const VolumeStack end = {OBJECT_NONE, SHADER_NONE};
  integrator_state_write_shadow_volume_stack(shadow_state, index, end);
}

/* A mesh emitter whose own material has a volume (a bulb of tinted glass, glowing liquid): its
 * photons start on the volume's boundary, where the trace above can't tell the side, and the
 * host doesn't count the emitter's own bounds. A photon is inside the emitter's volume exactly if
 * it leaves on the back of its triangle, as a camera path's ray that hits the triangle from that
 * side is, and its shadow ray to it. */
ccl_device_inline void photon_volume_stack_set_emitter(KernelGlobals kg,
                                                       IntegratorShadowState shadow_state,
                                                       const int object,
                                                       const int shader,
                                                       const bool inside)
{
  int size = 0;
  for (int i = 0;; i++) {
    const VolumeStack entry = integrator_state_read_shadow_volume_stack(shadow_state, i);
    if (entry.shader == SHADER_NONE) {
      break;
    }
    if (entry.object != object) {
      if (size != i) {
        integrator_state_write_shadow_volume_stack(shadow_state, size, entry);
      }
      size++;
    }
  }
  if (inside && size < kernel_data.volume_stack_size - 1) {
    const VolumeStack own = {object, shader};
    integrator_state_write_shadow_volume_stack(shadow_state, size++, own);
  }
  const VolumeStack end = {OBJECT_NONE, SHADER_NONE};
  integrator_state_write_shadow_volume_stack(shadow_state, size, end);
}

/* Transmittance of the volumes on the photon's stack along `ray` from ray->tmin to tmax: what
 * stock gives a shadow ray over the same segment and stack
 * (integrate_transparent_volume_shadow()): exact for homogeneous volumes, else by null scattering
 * or, with Volumes > Biased, ray marching. Its random numbers come from the photon's own seed and
 * pass (set on the shadow path at the start) and the step. */
#  ifdef __KERNEL_GPU__
ccl_device_noinline bool photon_volume_stack_coeffs(KernelGlobals kg,
                                                    IntegratorShadowState volume_state,
                                                    const ccl_private KernelPhotonEmit *emit,
                                                    const PathRayVisibility visibility,
                                                    ccl_private Spectrum *r_sigma_t,
                                                    ccl_private Spectrum *r_sigma_s,
                                                    ccl_private uint *r_flags);
#  endif

/* The segment's transmittance through the volumes on the photon's stack, as stock's shadow rays
 * have it. On the GPU (`emit` given) a homogeneous stack takes it from the pass's coefficient table
 * (photon_volume_stack_coeffs()), as volume_shadow_null_scattering() computes it from an evaluation
 * of the stack: the same up to float order. */
ccl_device Spectrum photon_volume_transmittance(KernelGlobals kg,
                                                IntegratorShadowState shadow_state,
                                                const ccl_private Ray *ray,
                                                const float tmax,
                                                const int step,
                                                const ccl_private KernelPhotonEmit *emit)
{
  if (integrator_state_shadow_volume_stack_is_empty(kg, shadow_state)) {
    return one_spectrum();
  }
#  ifdef __KERNEL_GPU__
  if (emit != nullptr && emit->num_volume_slots != 0 &&
      !kernel_data.integrator.volume_ray_marching && volume_is_homogeneous<true>(kg, shadow_state))
  {
    Spectrum sigma_t;
    Spectrum sigma_s;
    uint flags;
    if (photon_volume_stack_coeffs(kg,
                                   shadow_state,
                                   emit,
                                   PATH_RAY_VISIBILITY_SHADOW,
                                   &sigma_t,
                                   &sigma_s,
                                   &flags))
    {
      Spectrum transmittance = one_spectrum();
      if ((flags & SR_EXTINCTION) && !is_zero(sigma_t)) {
        transmittance *= volume_color_transmittance(sigma_t, tmax - ray->tmin);
      }
      return transmittance;
    }
  }
#  else
  (void)emit;
#  endif
  Ray segment = *ray;
  segment.tmax = tmax;
  segment.dP = differential_zero_compact();
  segment.dD = differential_zero_compact();
  integrator_state_write_shadow_ray(shadow_state, &segment);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, rng_offset) = PRNG_BOUNCE_NUM * (step + 1);
  Spectrum transmittance = one_spectrum();
#  ifdef __KERNEL_OPTIX__
  if (integrate_transparent_volume_shadow(kg, shadow_state, 0, 0, 0, &transmittance) ==
      TRANSPARENT_SHADOW_EVAL_CACHE_MISS)
  {
    /* A density texture's tile isn't loaded yet: the batch is traced again once it is, as for
     * the trace's other shader evaluations. (A miss on a segment that dims the photon to nothing
     * is reported as opaque instead, as to stock's shadow rays.) */
    photon_gpu_cache_miss();
  }
#  else
  integrate_transparent_volume_shadow(kg, shadow_state, 0, 0, 0, &transmittance);
#  endif
  return transmittance;
}

/* What a photon's segment does in the volumes on its stack. */
enum PhotonVolumeEvent {
  /* Volume Caustics off, or volumes that don't scatter: the segment only dims the photon
   * (photon_volume_transmittance()). */
  PHOTON_VOLUME_DIM,
  /* The photon crosses the segment. */
  PHOTON_VOLUME_PASS,
  /* The photon scatters in it. */
  PHOTON_VOLUME_SCATTER,
};

/* A photon's scatter in a volume: where along the ray, the new direction, and the phase
 * functions' weight times the scattering coefficient; and for the GPU's volume photon record
 * (photon_volume_record_encode()) the scattering coefficient there and photon_phases_g_bits(). */
struct PhotonVolumeScatter {
  float t;
  float3 D;
  Spectrum weight;
  Spectrum sigma_s;
  uint g_bits;
};

/* A volume photon whose caustic share, throughput - throughput_kept, is at most this share of its
 * throughput is a float residue, not stored (M3.T5): a path that no cut touched keeps the two
 * equal but for rounding, about 1e-7 of the throughput (in world fog the CPU stored 9 times as many
 * such residues, of power about 1e-11, as real volume photons, and the volume budget counted
 * them). A real share below it (a closure carrying a hundred-thousandth of a vertex's light) is
 * lost: at most that share of those photons' light. */
#  define PHOTON_VOLUME_RESIDUE 1e-5f

/* What a GPU volume record keeps of the phase functions `phases` where the photon scattered: if
 * they are exactly one Henyey-Greenstein lobe, its anisotropy g (float bits), with which the beam
 * through a heterogeneous volume evaluates the photon where the camera's phase functions are one
 * such lobe too (photon_beam_accumulate()), so that an anisotropy that varies in space is the
 * photon's own; else PHOTON_VOLUME_RECORD_NO_G. */
ccl_device_inline uint photon_phases_g_bits(const ccl_private ShaderVolumePhases *phases)
{
  if (phases->num_closure == 1 &&
      phases->closure[0].type == CLOSURE_VOLUME_HENYEY_GREENSTEIN_ID)
  {
    return __float_as_uint(volume_phase_get_g(&phases->closure[0]));
  }
  return PHOTON_VOLUME_RECORD_NO_G;
}


/* The segment's volumes evaluated for the photon at its start, as volume_shader_sample() takes
 * them. */
ccl_device_inline void photon_volume_segment_eval(KernelGlobals kg,
                                                  IntegratorShadowState volume_state,
                                                  const ccl_private KernelPhotonEmit *emit,
                                                  const int step,
                                                  const ccl_private Ray *segment,
                                                  ccl_private ShaderData *sd)
{
  shader_setup_from_volume(sd, segment, OBJECT_NONE);
  sd->lcg_state = lcg_state_init(
      INTEGRATOR_STATE(volume_state, shadow_path, rng_pixel), uint(step), emit->pass, 0x15b4f88d);
  photon_volume_shader_eval<true>(
      kg, volume_state, sd, PHOTON_VOLUME_VISIBILITY, PATH_RAY_FLAG_NONE);
}

#  ifdef __KERNEL_GPU__
/* The coefficient table of homogeneous volumes (KernelPhotonVolumeCoeff): the cost of a photon's
 * segment in fog was the evaluation of the fog's shader, for coefficients that a homogeneous volume
 * has constant (M3.T0, Q4). The table's entry of a stack entry, if it is valid. */
ccl_device_inline const ccl_global KernelPhotonVolumeCoeff *photon_volume_coeff_find(
    const ccl_private KernelPhotonEmit *emit, const VolumeStack &entry)
{
  const uint mask = emit->num_volume_slots - 1u;
  const int shader = entry.shader & SHADER_MASK;
  uint slot = hash_uint2(uint(entry.object), uint(shader)) & mask;
  for (uint n = 0; n <= mask; n++, slot = (slot + 1u) & mask) {
    const int2 key = emit->volume_keys[slot];
    if (key.y < 0) {
      return nullptr;
    }
    if (key.x == entry.object && key.y == shader) {
      const ccl_global KernelPhotonVolumeCoeff *coeff = &emit->volume_coeffs[slot];
      return (coeff->flags & PHOTON_VOLUME_COEFF_VALID) ? coeff : nullptr;
    }
  }
  return nullptr;
}

/* The phase functions of the photon's homogeneous volume stack where the volumes it sees scatter,
 * from the table, as volume_shader_copy_phases() copies them from an evaluation of the stack. False
 * if an entry has more than the table holds. */
ccl_device_inline bool photon_volume_stack_phases(KernelGlobals kg,
                                                  IntegratorShadowState volume_state,
                                                  const ccl_private KernelPhotonEmit *emit,
                                                  ccl_private ShaderVolumePhases *phases)
{
  phases->num_closure = 0;
  for (int i = 0;; i++) {
    const VolumeStack entry = integrator_state_read_shadow_volume_stack(volume_state, i);
    if (entry.shader == SHADER_NONE) {
      return true;
    }
    if (entry.object != OBJECT_NONE &&
        !(kernel_data_fetch(objects, entry.object).visibility & PHOTON_VOLUME_VISIBILITY))
    {
      continue;
    }
    const ccl_global KernelPhotonVolumeCoeff *coeff = photon_volume_coeff_find(emit, entry);
    if (coeff == nullptr || (coeff->flags & PHOTON_VOLUME_COEFF_MANY_PHASES)) {
      return false;
    }
    for (int k = 0; k < coeff->num_phases; k++) {
      if (phases->num_closure >= MAX_VOLUME_CLOSURE) {
        return true;
      }
      phases->closure[phases->num_closure++] = coeff->phases[k];
    }
  }
}

ccl_device_noinline bool photon_volume_stack_coeffs(KernelGlobals kg,
                                                    IntegratorShadowState volume_state,
                                                    const ccl_private KernelPhotonEmit *emit,
                                                    const PathRayVisibility visibility,
                                                    ccl_private Spectrum *r_sigma_t,
                                                    ccl_private Spectrum *r_sigma_s,
                                                    ccl_private uint *r_flags)
{
  Spectrum sigma_t = zero_spectrum();
  Spectrum sigma_s = zero_spectrum();
  uint flags = 0;
  int num_closure = 0;
  for (int i = 0;; i++) {
    const VolumeStack entry = integrator_state_read_shadow_volume_stack(volume_state, i);
    if (entry.shader == SHADER_NONE) {
      break;
    }
    /* As volume_shader_eval_entry() skips the volumes the ray doesn't see. */
    if (entry.object != OBJECT_NONE &&
        !(kernel_data_fetch(objects, entry.object).visibility & visibility))
    {
      continue;
    }
    const ccl_global KernelPhotonVolumeCoeff *coeff = photon_volume_coeff_find(emit, entry);
    if (coeff == nullptr) {
      return false;
    }
    const uint coeff_flags = coeff->flags;
    if (coeff_flags & PHOTON_VOLUME_COEFF_EXTINCTION) {
      const Spectrum t = rgb_to_spectrum(
          make_float3(coeff->sigma_t[0], coeff->sigma_t[1], coeff->sigma_t[2]));
      sigma_t = (flags & SR_EXTINCTION) ? sigma_t + t : t;
      flags |= SR_EXTINCTION;
    }
    if (coeff_flags & PHOTON_VOLUME_COEFF_SCATTER) {
      sigma_s += rgb_to_spectrum(
          make_float3(coeff->sigma_s[0], coeff->sigma_s[1], coeff->sigma_s[2]));
      flags |= SR_SCATTER;
    }
    num_closure += coeff->num_closure;
  }
  /* An evaluation of the stack would drop closures beyond this. */
#    ifdef __KERNEL_OPTIX_PHOTON_LEAN__
  if (num_closure > min(kernel_data.max_closures, MAX_CLOSURE)) {
#    else
  if (num_closure > kernel_data.max_closures) {
#    endif
    return false;
  }
  *r_sigma_t = sigma_t;
  *r_sigma_s = sigma_s;
  *r_flags = flags;
  return true;
}
#  endif

/* A random number of a null-scattering walk after its first collision, below 1 so that an
 * exponential step stays finite. */
ccl_device_inline float photon_volume_walk_rand(ccl_private uint *lcg)
{
  return fminf(lcg_step_float(lcg), 0.99999994f);
}

/* The next tentative collision of a null-scattering walk along `ray` from *t, against the
 * majorants of stock's volume octrees (`octree`, set up by volume_octree_setup()), as a camera
 * path steps through a heterogeneous segment (volume_integrate_advance(), without guiding and
 * equiangular sampling): an exponential step at the majorant of the current leaf, carried into the
 * next leaf with `rand` rescaled. *dt is the step from the previous collision or leaf entry and
 * *sigma_max the majorant it was taken at. Returns false at the end of the segment. */
template<const bool shadow, typename IntegratorGenericState>
ccl_device_inline bool photon_volume_walk_advance(KernelGlobals kg,
                                                  const ccl_private Ray *ccl_restrict ray,
                                                  ccl_private ShaderData *ccl_restrict sd,
                                                  const IntegratorGenericState state,
                                                  const ccl_private RNGState *rng_state,
                                                  const PathRayVisibility visibility,
                                                  const uint32_t path_flag,
                                                  ccl_private OctreeTracing &octree,
                                                  float rand,
                                                  ccl_private float *t,
                                                  ccl_private float *dt,
                                                  ccl_private float *sigma_max)
{
  for (;;) {
    const float sigma = octree.sigma.max;
    const float residual_optical_depth = (octree.t.max - *t) * sigma;
    if (sigma != 0.0f) {
      *dt = sample_exponential_distribution(rand, sigma);
      if (*t + *dt <= octree.t.max) {
        *t += *dt;
        *sigma_max = sigma;
        return true;
      }
    }
    if (!volume_octree_advance<shadow>(
            kg, ray, sd, state, rng_state, visibility, path_flag, octree))
    {
      return false;
    }
    *t = octree.t.min;
    rand = saturatef(1.0f - (1.0f - rand) * expf(residual_optical_depth));
  }
}

/* Volume Caustics: free flight of the photon's segment from ray->tmin to tmax through a stack that
 * holds a heterogeneous volume, by stock's null scattering (volume_integrate_heterogeneous() and
 * volume_integrate_step_scattering(), without guiding, direct light and emission): delta tracking
 * against the octrees' majorants, and at each tentative collision the coefficients of the whole
 * stack decide between a scatter and a null event with stock's probability, picked by the photon's
 * throughput and the albedo. *weight is the product of the null events' weights sigma_n /
 * (majorant P(null)), times 1 / (majorant P(scatter)) for a scatter: the event's T(t) / pdf(t) as
 * in photon_volume_sample(). Where nothing scatters the walk only dims the photon (ratio
 * tracking). The first collision takes the step's 4D random number (distance, event, and the
 * phase's two), the later ones the photon's own LCG for the step. */
ccl_device_noinline PhotonVolumeEvent
photon_volume_sample_heterogeneous(KernelGlobals kg,
                                   IntegratorShadowState volume_state,
                                   const ccl_private KernelPhotonEmit *emit,
                                   const uint photon_index,
                                   const int step,
                                   const ccl_private Ray *ray,
                                   const float tmax,
                                   const Spectrum channel_weights,
                                   ccl_private Spectrum *weight,
                                   ccl_private PhotonVolumeScatter *scatter)
{
  ShaderData sd;
  Ray segment = *ray;
  segment.tmax = tmax;
  shader_setup_from_volume(&sd, &segment, OBJECT_NONE);
  const uint rng_pixel = INTEGRATOR_STATE(volume_state, shadow_path, rng_pixel);
  sd.lcg_state = lcg_state_init(rng_pixel, uint(step), emit->pass, 0x15b4f88d);
  uint lcg = lcg_state_init(rng_pixel, uint(step), emit->pass, 0x6d2b79f5);
  /* Random numbers for stock's majorant estimate of a volume with a Light Path node. */
  RNGState rng_state;
  rng_state.rng_pixel = rng_pixel;
  rng_state.rng_offset = PRNG_BOUNCE_NUM * (step + 1);
  rng_state.sample = emit->pass;
  path_state_rng_scramble(&rng_state, 0x2c3b1a4e);

  *weight = one_spectrum();
  OctreeTracing octree(segment.tmin);
  if (!volume_octree_setup<true>(kg,
                                 &segment,
                                 &sd,
                                 volume_state,
                                 &rng_state,
                                 PHOTON_VOLUME_VISIBILITY,
                                 PATH_RAY_FLAG_NONE,
                                 octree))
  {
    return PHOTON_VOLUME_PASS;
  }

  const float4 rand = sobol_burley_sample_4D(
      photon_index, PHOTON_RNG_VOLUME_BASE + uint(step), emit->seed, 0xffffffff);
  float rand_distance = rand.x;
  float rand_event = rand.y;
  Spectrum throughput = one_spectrum();
  float t = segment.tmin;
  for (int i = 0; i < VOLUME_MAX_STEPS; i++) {
    float dt;
    float sigma_max;
    if (!photon_volume_walk_advance<true>(kg,
                                          &segment,
                                          &sd,
                                          volume_state,
                                          &rng_state,
                                          PHOTON_VOLUME_VISIBILITY,
                                          PATH_RAY_FLAG_NONE,
                                          octree,
                                          rand_distance,
                                          &t,
                                          &dt,
                                          &sigma_max))
    {
      break;
    }

    /* The coefficients at the collision, as volume_shader_sample() takes them. */
    sd.P = segment.P + segment.D * t;
    photon_volume_shader_eval<true>(
        kg, volume_state, &sd, PHOTON_VOLUME_VISIBILITY, PATH_RAY_FLAG_NONE);
    VolumeShaderCoefficients coeff ccl_optional_struct_init;
    coeff.sigma_t = (sd.runtime_flag & SR_EXTINCTION) ? sd.closure_transparent_extinction :
                                                        zero_spectrum();
    coeff.sigma_s = zero_spectrum();
    coeff.emission = zero_spectrum();
    if (sd.runtime_flag & SR_SCATTER) {
      for (int j = 0; j < sd.num_closure; j++) {
        if (CLOSURE_IS_VOLUME(sd.closure[j].type)) {
          coeff.sigma_s += sd.closure[j].weight;
        }
      }
    }

    /* Null-scattering weights as volume_integrate_step_scattering() takes them. */
    float majorant;
    const Spectrum sigma_n = volume_null_event_coefficients(coeff.sigma_t, sigma_max, majorant);
    throughput *= (majorant != sigma_max) ? expf((sigma_max - majorant) * dt) / sigma_max :
                                            1.0f / majorant;
    if (reduce_add(coeff.sigma_s) == 0.0f) {
      throughput *= sigma_n;
    }
    else {
      const float prob_s = volume_scatter_probability(
          coeff, sigma_n, channel_weights * fabs(throughput));
      if (rand_event < prob_s) {
        *weight = throughput / prob_s;
        scatter->t = t;
        /* The phase functions at the collision, sampled as integrate_volume_phase_scatter()
         * does. */
        ShaderVolumePhases phases;
        volume_shader_copy_phases(&phases, &sd);
        float2 rand_phase = make_float2(rand.z, rand.w);
        const ccl_private ShaderVolumeClosure *svc = volume_shader_phase_pick(&phases,
                                                                              &rand_phase);
        BsdfEval phase_eval ccl_optional_struct_init;
        float3 wo ccl_optional_struct_init;
        float phase_pdf = 0.0f;
        float sampled_roughness = 1.0f;
        volume_shader_phase_sample(
            &sd, &phases, svc, rand_phase, &phase_eval, &wo, &phase_pdf, &sampled_roughness);
        scatter->D = ray->D;
        scatter->weight = zero_spectrum();
        scatter->sigma_s = coeff.sigma_s;
        scatter->g_bits = photon_phases_g_bits(&phases);
        if (phase_pdf != 0.0f && !bsdf_eval_is_zero(&phase_eval)) {
          scatter->D = normalize(wo);
          scatter->weight = coeff.sigma_s * (bsdf_eval_sum(&phase_eval) / phase_pdf);
        }
        return PHOTON_VOLUME_SCATTER;
      }
      throughput *= safe_divide(sigma_n, 1.0f - prob_s);
    }
    if (is_zero(throughput)) {
      break;
    }
    rand_distance = photon_volume_walk_rand(&lcg);
    rand_event = photon_volume_walk_rand(&lcg);
  }
  *weight = throughput;
  return PHOTON_VOLUME_PASS;
}

/* The object of the last volume on the photon's stack: stock's light-linking receiver at a volume
 * scatter is sd->object, which volume_shader_eval() leaves at the stack's last entry. */
ccl_device_inline int photon_volume_stack_last_object(IntegratorShadowState volume_state)
{
  int object = OBJECT_NONE;
  for (int i = 0;; i++) {
    const VolumeStack entry = integrator_state_read_shadow_volume_stack(volume_state, i);
    if (entry.shader == SHADER_NONE) {
      return object;
    }
    object = entry.object;
  }
}

/* Whether a volume on the photon's stack can scatter (PHOTON_SHADER_VOLUME_SCATTER, told from the
 * shader graph on the host). */
ccl_device_inline bool photon_volume_stack_can_scatter(KernelGlobals kg,
                                                       IntegratorShadowState volume_state)
{
  for (int i = 0;; i++) {
    const VolumeStack entry = integrator_state_read_shadow_volume_stack(volume_state, i);
    if (entry.shader == SHADER_NONE) {
      return false;
    }
    if (kernel_data_fetch(shaders, entry.shader & SHADER_MASK).photon_flags &
        PHOTON_SHADER_VOLUME_SCATTER)
    {
      return true;
    }
  }
}

/* Whether a volume on the camera path's stack can scatter (PHOTON_SHADER_VOLUME_SCATTER). */
ccl_device_inline bool photon_camera_volume_stack_can_scatter(KernelGlobals kg,
                                                              ConstIntegratorState state)
{
  for (int i = 0;; i++) {
    const VolumeStack entry = integrator_state_read_volume_stack(state, i);
    if (entry.shader == SHADER_NONE) {
      return false;
    }
    if (kernel_data_fetch(shaders, entry.shader & SHADER_MASK).photon_flags &
        PHOTON_SHADER_VOLUME_SCATTER)
    {
      return true;
    }
  }
}

/* Whether a volume shader on the photon's stack has a Light Path node, so that what it gives
 * photons can differ from what it gives camera paths (PHOTON_FLAG_VOLUME_CAMERA_SIGMA). */
ccl_device_inline bool photon_volume_stack_has_light_path(KernelGlobals kg,
                                                          IntegratorShadowState volume_state)
{
  for (int i = 0;; i++) {
    const VolumeStack entry = integrator_state_read_shadow_volume_stack(volume_state, i);
    if (entry.shader == SHADER_NONE) {
      return false;
    }
    if (kernel_data_fetch(shaders, entry.shader & SHADER_MASK).flags & SD_HAS_LIGHT_PATH_NODE) {
      return true;
    }
  }
}

/* Whether the volumes on the photon's stack receive caustics (none has Receive off). */
ccl_device_inline bool photon_volume_stack_receives(KernelGlobals kg,
                                                    IntegratorShadowState volume_state)
{
  for (int i = 0;; i++) {
    const VolumeStack entry = integrator_state_read_shadow_volume_stack(volume_state, i);
    if (entry.shader == SHADER_NONE) {
      return true;
    }
    if (entry.object != OBJECT_NONE &&
        (kernel_data_fetch(object_flag, entry.object) & SD_OBJECT_PHOTON_NO_RECEIVE))
    {
      return false;
    }
  }
}

/* Whether the volumes on the photon's stack give a shadow ray (photon_volume_transmittance()) the
 * same coefficients as the photon's own evaluation with PHOTON_VOLUME_VISIBILITY: their objects
 * are seen by both or by neither, and no shader has a Light Path node. */
ccl_device_inline bool photon_volume_stack_shadow_alike(KernelGlobals kg,
                                                        IntegratorShadowState volume_state)
{
  for (int i = 0;; i++) {
    const VolumeStack entry = integrator_state_read_shadow_volume_stack(volume_state, i);
    if (entry.shader == SHADER_NONE) {
      return true;
    }
    if (kernel_data_fetch(shaders, entry.shader & SHADER_MASK).flags & SD_HAS_LIGHT_PATH_NODE) {
      return false;
    }
    if (entry.object != OBJECT_NONE) {
      const uint visibility = kernel_data_fetch(objects, entry.object).visibility;
      if (!(visibility & PATH_RAY_VISIBILITY_SHADOW) != !(visibility & PHOTON_VOLUME_VISIBILITY)) {
        return false;
      }
    }
  }
}

/* Volume Caustics: free-flight sampling of the photon's segment from ray->tmin to tmax through the
 * volumes on its stack, as a camera path samples a homogeneous segment
 * (volume_integrate_homogeneous(), without guiding): the coefficients of every volume on the
 * stack at the segment's start, a color channel picked by the photon's throughput and the albedo,
 * an exponential distance in that channel with scatter probability 1 - T(segment). *weight is the
 * event's T(t) / pdf(t) for a scatter at t, the pdf summed over the channels, or T(segment) /
 * P(pass). A scatter then samples a direction from the phase functions as
 * integrate_volume_phase_scatter() does. A stack with a heterogeneous volume goes to
 * photon_volume_sample_heterogeneous() if one of its volumes can scatter, else it is left to
 * photon_volume_transmittance() as without the setting; so are homogeneous volumes that don't
 * scatter where the shadow ray sees them alike. Not inlined, so that its ShaderData doesn't sit on
 * the stack next to the trace loop's. */
ccl_device_noinline PhotonVolumeEvent
photon_volume_sample(KernelGlobals kg,
                     IntegratorShadowState volume_state,
                     const ccl_private KernelPhotonEmit *emit,
                     const uint photon_index,
                     const int step,
                     const ccl_private Ray *ray,
                     const float tmax,
                     const Spectrum channel_weights,
                     ccl_private Spectrum *weight,
                     ccl_private PhotonVolumeScatter *scatter)
{
  if (!(kernel_data.integrator.use_photon_caustics & PHOTON_CAUSTICS_KERNEL_USE_VOLUME) ||
      integrator_state_shadow_volume_stack_is_empty(kg, volume_state))
  {
    return PHOTON_VOLUME_DIM;
  }
  if (!volume_is_homogeneous<true>(kg, volume_state)) {
    if (!photon_volume_stack_can_scatter(kg, volume_state)) {
      /* Heterogeneous absorption alone: only dimmed, as without the setting. */
      return PHOTON_VOLUME_DIM;
    }
    return photon_volume_sample_heterogeneous(
        kg, volume_state, emit, photon_index, step, ray, tmax, channel_weights, weight, scatter);
  }

  /* The coefficients, as volume_shader_sample() takes them: on the GPU from the pass's table
   * (photon_volume_stack_coeffs()), the volumes then evaluated only for a scatter's phase functions;
   * else from an evaluation of the stack. */
  ShaderData sd;
  Ray segment = *ray;
  segment.tmax = tmax;
  Spectrum sigma_s = zero_spectrum();
  Spectrum sigma_t = zero_spectrum();
  bool evaluated = false;
#  ifdef __KERNEL_GPU__
  uint flags = 0;
  if (emit->num_volume_slots == 0 ||
      !photon_volume_stack_coeffs(kg,
                                  volume_state,
                                  emit,
                                  PHOTON_VOLUME_VISIBILITY,
                                  &sigma_t,
                                  &sigma_s,
                                  &flags))
#  endif
  {
    photon_volume_segment_eval(kg, volume_state, emit, step, &segment, &sd);
    evaluated = true;
    if (sd.runtime_flag & SR_SCATTER) {
      for (int i = 0; i < sd.num_closure; i++) {
        if (CLOSURE_IS_VOLUME(sd.closure[i].type)) {
          sigma_s += sd.closure[i].weight;
        }
      }
    }
    if (sd.runtime_flag & SR_EXTINCTION) {
      sigma_t = sd.closure_transparent_extinction;
    }
  }
  const float ray_length = tmax - ray->tmin;
  if (is_zero(sigma_s)) {
    /* Absorption only: the segment's transmittance from these coefficients, the same as the
     * shadow ray's (photon_volume_transmittance()) when the volumes look the same to it. */
    if (!photon_volume_stack_shadow_alike(kg, volume_state)) {
      return PHOTON_VOLUME_DIM;
    }
    *weight = is_zero(sigma_t) ? one_spectrum() : volume_color_transmittance(sigma_t, ray_length);
    return PHOTON_VOLUME_PASS;
  }

  const Spectrum transmittance = volume_color_transmittance(sigma_t, ray_length);
  const Spectrum albedo = safe_divide_color(sigma_s, sigma_t);
  const float4 rand = sobol_burley_sample_4D(
      photon_index, PHOTON_RNG_VOLUME_BASE + uint(step), emit->seed, 0xffffffff);
  float rchannel = rand.y;
  Spectrum channel_pdf;
  const int channel = volume_sample_channel(albedo * (one_spectrum() - transmittance) +
                                                transmittance,
                                            channel_weights,
                                            &rchannel,
                                            &channel_pdf);
  const Spectrum scatter_prob = one_spectrum() - transmittance;
  const float scatter_pdf_channel = volume_channel_get(scatter_prob, channel);
  if (!(rand.x < scatter_pdf_channel)) {
    *weight = safe_divide(transmittance, dot(one_spectrum() - scatter_prob, channel_pdf));
    return PHOTON_VOLUME_PASS;
  }
  const Interval<float> t_range = {0.0f, ray_length};
  const float dt = sample_exponential_distribution(
      rand.x / scatter_pdf_channel, volume_channel_get(sigma_t, channel), t_range);
  const float pdf = dot(pdf_exponential_distribution(dt, sigma_t, t_range) * scatter_prob,
                        channel_pdf);
  *weight = safe_divide(volume_color_transmittance(sigma_t, dt), pdf);
  scatter->t = ray->tmin + dt;

  ShaderVolumePhases phases;
#  ifdef __KERNEL_GPU__
  if (!evaluated && photon_volume_stack_phases(kg, volume_state, emit, &phases)) {
    /* The phase functions from the table; the shader data only for the sampling's directions. */
    shader_setup_from_volume(&sd, &segment, OBJECT_NONE);
  }
  else
#  endif
  {
    if (!evaluated) {
      photon_volume_segment_eval(kg, volume_state, emit, step, &segment, &sd);
    }
    volume_shader_copy_phases(&phases, &sd);
  }
  sd.P = ray->P + ray->D * scatter->t;
  float2 rand_phase = make_float2(rand.z, rand.w);
  const ccl_private ShaderVolumeClosure *svc = volume_shader_phase_pick(&phases, &rand_phase);
  BsdfEval phase_eval ccl_optional_struct_init;
  float3 wo ccl_optional_struct_init;
  float phase_pdf = 0.0f;
  float sampled_roughness = 1.0f;
  volume_shader_phase_sample(
      &sd, &phases, svc, rand_phase, &phase_eval, &wo, &phase_pdf, &sampled_roughness);
  scatter->D = ray->D;
  scatter->weight = zero_spectrum();
  scatter->sigma_s = sigma_s;
  scatter->g_bits = photon_phases_g_bits(&phases);
  if (phase_pdf != 0.0f && !bsdf_eval_is_zero(&phase_eval)) {
    scatter->D = normalize(wo);
    scatter->weight = sigma_s * (bsdf_eval_sum(&phase_eval) / phase_pdf);
  }
  return PHOTON_VOLUME_SCATTER;
}

/* Collisions of the beam estimate's transmittance walk held at once, and the transmittance below
 * which the walk goes on by Russian roulette (integrate_volume_photon_gather_heterogeneous()). */
#  define PHOTON_BEAM_WALK_SIZE 32
#  define PHOTON_BEAM_WALK_ROULETTE 0.05f

#  ifdef __KERNEL_OPTIX__
/* Copy the fields of a shader data before its closures (ShaderDataTinyStorage's part). */
ccl_device_inline void photon_shader_data_head_copy(ccl_private ShaderData *dst,
                                                    const ccl_private ShaderData *src)
{
  memcpy(dst, src, sizeof(ShaderDataTinyStorage));
}

/* The phase functions of the camera's volume stack at P into `phases` (none if nothing scatters
 * there), evaluated with the camera path's ray visibility and flags, as the CPU's gather evaluates
 * them at each photon's projection. Out of line, so that the module has the shader interpreter
 * once for both of photon_beam_chunk_phases()'s points. */
ccl_device_noinline bool photon_beam_phases_at(KernelGlobals kg,
                                               IntegratorState state,
                                               ccl_private ShaderData *sd,
                                               const float3 P,
                                               const PathRayVisibility visibility,
                                               const uint32_t path_flag,
                                               ccl_private ShaderVolumePhases *phases)
{
  sd->P = P;
  volume_shader_eval<false>(kg, state, sd, visibility, path_flag);
  phases->num_closure = 0;
  if (sd->runtime_flag & SR_SCATTER) {
    volume_shader_copy_phases(phases, sd);
  }
  return phases->num_closure > 0;
}

/* The camera's phase functions for the photons of the chunk [lo, hi) of a heterogeneous segment's
 * walk on the GPU, as the homogeneous gather takes the segment's (photon_volume_gather()): the
 * camera's volume stack evaluated once, at the chunk's midpoint on the camera ray, or, where
 * nothing scatters there (a pocket of a textured density), at the chunk's photon nearest the
 * midpoint, found by a beam trace that only looks (PhotonBeamQuery::probe). That is exact where
 * the phase functions' types and parameters and the ratios of their weights don't vary in space:
 * any one phase function, Mie's pair, or several on one density. Where they are one
 * Henyey-Greenstein lobe, photons that scattered in one lobe take their own g instead
 * (PhotonBeamQuery::chunk_single_hg), which keeps a textured anisotropy exact. Where they vary
 * otherwise (fog and smoke of different anisotropy whose densities vary apart, a textured
 * Fournier-Forand) the chunk's photons take those of that point. `sd` is the walk's (its wi
 * points to the camera), q->ray is set to the chunk, and q's walk to its transmittance. False if
 * the chunk has no photon that counts, or the stack scatters at neither point. */
ccl_device_inline bool photon_beam_chunk_phases(KernelGlobals kg,
                                                IntegratorState state,
                                                ccl_private ShaderData *sd,
                                                const ccl_global KernelPhotonMap *map,
                                                ccl_private PhotonBeamQuery *q,
                                                const float lo,
                                                const float hi,
                                                const PathRayVisibility visibility,
                                                const uint32_t path_flag,
                                                ccl_private ShaderVolumePhases *phases)
{
  const float mid = 0.5f * (lo + hi);
  bool found = photon_beam_phases_at(
      kg, state, sd, photon_beam_ray_point(&q->ray, mid), visibility, path_flag, phases);
  if (!found) {
    q->probe = true;
    q->probe_found = false;
    q->probe_mid = mid;
    photon_beam_trace(map, q, lo, hi);
    q->probe = false;
    found = q->probe_found &&
            photon_beam_phases_at(kg, state, sd, q->probe_P, visibility, path_flag, phases);
  }
  /* One Henyey-Greenstein lobe: photons that scattered in one too take their own g
   * (photon_beam_accumulate()). */
  q->chunk_single_hg = found && photon_phases_g_bits(phases) != PHOTON_VOLUME_RECORD_NO_G;
  /* The scattering coefficient there, the sum of the phase functions' weights, for photons whose
   * power leaves theirs out (PHOTON_FLAG_VOLUME_CAMERA_SIGMA). */
  q->sigma_s = zero_spectrum();
  for (int i = 0; found && i < phases->num_closure; i++) {
    q->sigma_s += phases->closure[i].weight;
  }
  return found;
}
#  endif

/* The beam estimate on a camera segment through a stack with a heterogeneous volume (X), declared
 * in photon_caustics.h, on the paths integrate_volume_photon_gather() gathers on for a homogeneous
 * one: every volume photon within r of the segment adds T(tmin, t) sigma_s phase power / (pi r^2)
 * at its distance t along the ray. sigma_s and the phase functions are the camera's stack's at
 * that point (the photon's projection), evaluated per photon as the camera's own scatter there
 * would see them. T comes from one ratio-tracking walk along the segment against stock's octree
 * majorants: the running product of 1 - sigma_t / majorant over the tentative collisions before t
 * is an unbiased estimate for every t at once (and for any majorant); below
 * PHOTON_BEAM_WALK_ROULETTE it goes on by Russian roulette. The walk is held in chunks of
 * PHOTON_BEAM_WALK_SIZE collisions, each gathering the photons whose t lies in its interval. On the
 * GPU each photon brings its own scattering coefficient (or takes the chunk's point's, see
 * PHOTON_FLAG_VOLUME_CAMERA_SIGMA), and a chunk's photons take the phase functions of one point of
 * it (photon_beam_chunk_phases()). A stack whose volumes can't scatter (absorption-only smoke while
 * fog elsewhere has Volume Caustics on) gathers nothing and takes no walk. */
ccl_device_noinline void integrate_volume_photon_gather_heterogeneous(
    KernelGlobals kg,
    IntegratorState state,
    const ccl_private Ray *ray,
    ccl_private ShaderData *segment_sd,
    const ccl_private RNGState *rng_state,
    ccl_global float *ccl_restrict render_buffer)
{
  const ccl_global KernelPhotonMap *map = photon_kernel_map(kg, state);
#  ifdef __PHOTON_CLASS_RULE__
  /* The test filter keeping only the direct caustic (M3.11.T1): volume light is never direct. */
  if (map == nullptr || map->num_volume_photons == 0 ||
      (kernel_data.integrator.photon_class_debug & PHOTON_CLASS_DEBUG_KEEP_DIRECT))
  {
    return;
  }
#  else
  if (map == nullptr || map->num_volume_photons == 0) {
    return;
  }
#  endif
  /* On the GPU a segment whose integration missed the image cache is shaded again
   * (integrator_path_cache_miss()): it gathers then, once. */
  if (segment_sd->runtime_flag & SR_CACHE_MISS) {
    return;
  }
  /* A path that can't scatter here (PATH_RAY_TERMINATE) gets no light scattered in from path
   * tracing either, as a homogeneous segment's attenuation-only case. */
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);
  if (path_flag & (PATH_RAY_DIFFUSE_ANCESTOR | PATH_RAY_VOLUME_CAUSTICS |
                   PATH_RAY_SHADOW_CATCHER_PASS | PATH_RAY_TERMINATE))
  {
    return;
  }
  const float continuation_probability = INTEGRATOR_STATE(state, path, continuation_probability);
  if (!(continuation_probability > 0.0f)) {
    return;
  }
  /* Volumes that can't scatter (PHOTON_SHADER_VOLUME_SCATTER, told from their shader graphs on the
   * host) scatter no photon light toward the camera: no walk. */
  if (!photon_camera_volume_stack_can_scatter(kg, state) ||
      !photon_camera_volume_stack_receives(kg, state))
  {
    return;
  }
  /* The part of the segment within r of the volume photons. */
  const float r = map->radius;
  const float3 r3 = make_float3(r, r, r);
  Interval<float> t_range = {ray->tmin, ray->tmax};
  if (!ray_aabb_intersect(float3(map->volume_bounds_min) - r3,
                          float3(map->volume_bounds_max) + r3,
                          ray->P,
                          ray->D,
                          &t_range))
  {
    return;
  }

#  ifdef __KERNEL_OPTIX__
  /* On the GPU the walk and the chunks' phase functions (photon_beam_chunk_phases()) use the
   * segment's own shader data, which stock's integration of the segment was done with: what stock
   * reads of it after that lies before the closures (the scatters' phase functions are copied out,
   * VolumeIntegrateResult), so those fields are saved here and restored when the gather is done.
   * The walk thus needs no shader data of its own, and a chunk's evaluation with closures no room
   * for them on the stack, which OptiX gives every thread the device can run. The photons bring
   * their scattering coefficient (photon_volume_record_encode()). */
  ShaderDataTinyStorage saved_storage;
  ccl_private ShaderData *saved = AS_SHADER_DATA(&saved_storage);
  photon_shader_data_head_copy(saved, segment_sd);
  ccl_private ShaderData &sd = *segment_sd;
#  else
  ShaderData sd;
#  endif
  Ray segment = *ray;
  segment.tmax = t_range.max;
  shader_setup_from_volume(&sd, &segment, OBJECT_NONE);
  sd.lcg_state = lcg_state_init(
      rng_state->rng_pixel, rng_state->rng_offset, rng_state->sample, 0x3a1f6c55);
  uint lcg = lcg_state_init(
      rng_state->rng_pixel, rng_state->rng_offset, rng_state->sample, 0x71c9e2d3);
  RNGState walk_rng_state = *rng_state;
  path_state_rng_scramble(&walk_rng_state, 0x5b8e3f17);
  const PathRayVisibility visibility = INTEGRATOR_STATE(state, path, visibility);
  OctreeTracing octree(segment.tmin);
  if (!volume_octree_setup<false>(
          kg, &segment, &sd, state, &walk_rng_state, visibility, path_flag, octree))
  {
#  ifdef __KERNEL_OPTIX__
    photon_shader_data_head_copy(segment_sd, saved);
#  endif
    return;
  }

  ccl_global float *buffer = film_pass_pixel_render_buffer(kg, state, render_buffer);
  const Spectrum throughput = INTEGRATOR_STATE(state, path, throughput) / continuation_probability;
  const PhotonGatherBounces camera = photon_gather_camera_bounces(state);
  PhotonGatherPasses passes;
  const bool use_passes = photon_gather_passes_init(
      kg, state, map, path_flag, buffer, throughput, &passes);
  passes.split = false;

#  ifdef __KERNEL_OPTIX__
  /* The beam on RT cores: one query for every chunk of the walk (photon_beam_trace()), photons
   * measured from the same point for the whole segment, so that each counts in one chunk only
   * (photon_beam_ray_piece()), with the chunk's phase functions. */
  PhotonBeamQuery q;
  photon_beam_query_init(&q, map);
  q.camera = &camera;
  q.passes = use_passes ? &passes : nullptr;
  ShaderVolumePhases chunk_phases;
  q.sd = &sd;
  q.phases = &chunk_phases;
  photon_beam_ray_init(&q.ray, ray->P, ray->D, t_range.min, t_range.max, false, t_range.min);
#  else
  /* The grid's slabs along the ray's major axis, as photon_volume_gather() visits them. */
  const float3 aD = fabs(ray->D);
  const int axis = (aD.x >= aD.y && aD.x >= aD.z) ? 0 : (aD.y >= aD.z ? 1 : 2);
  const float3 P = photon_axis_first(ray->P, axis);
  const float3 D = photon_axis_first(ray->D, axis);
  const float inv = map->volume_cell_size_inv;

  PhotonGatherSum L;
  photon_gather_sum_init(&L);
#  endif
  float walk_t[PHOTON_BEAM_WALK_SIZE];
  Spectrum walk_T[PHOTON_BEAM_WALK_SIZE];
  /* The transmittance from the segment's start to lo, where the chunk starts. */
  Spectrum T_lo = one_spectrum();
  float lo = t_range.min;
  /* Where the walk ends: the segment's end, or where roulette ends it. */
  float t_end = t_range.max;
  float t = segment.tmin;
  int steps = 0;
  bool walk_end = false;
  while (!walk_end) {
    /* The chunk's collisions. */
    int n = 0;
    Spectrum T = T_lo;
    while (n < PHOTON_BEAM_WALK_SIZE) {
      float dt;
      float sigma_max;
      if (steps++ >= VOLUME_MAX_STEPS ||
          !photon_volume_walk_advance<false>(kg,
                                             &segment,
                                             &sd,
                                             state,
                                             &walk_rng_state,
                                             visibility,
                                             path_flag,
                                             octree,
                                             photon_volume_walk_rand(&lcg),
                                             &t,
                                             &dt,
                                             &sigma_max))
      {
        walk_end = true;
        break;
      }
      sd.P = segment.P + segment.D * t;
      T *= one_spectrum() -
           volume_shader_eval_extinction<false>(kg, state, &sd, visibility, path_flag) / sigma_max;
      const float T_max = reduce_max(fabs(T));
      if (T_max < PHOTON_BEAM_WALK_ROULETTE) {
        const float survive = T_max / PHOTON_BEAM_WALK_ROULETTE;
        T = (photon_volume_walk_rand(&lcg) < survive) ? T / survive : zero_spectrum();
      }
      if (t < lo) {
        T_lo = T;
      }
      else {
        walk_t[n] = t;
        walk_T[n++] = T;
      }
      if (is_zero(T)) {
        t_end = t;
        walk_end = true;
        break;
      }
    }
    if (is_zero(T_lo) && n == 0) {
      break;
    }
    /* The photons with t in [lo, hi), or to the walk's end in the last chunk. */
    const float hi = walk_end ? t_end : walk_t[n - 1];
#  ifdef __KERNEL_OPTIX__
    q.walk_t = walk_t;
    q.walk_T = walk_T;
    q.walk_n = n;
    q.T_lo = T_lo;
    photon_beam_ray_piece(&q.ray, lo, hi, !walk_end);
    if (photon_beam_chunk_phases(
            kg, state, &sd, map, &q, lo, hi, visibility, path_flag, &chunk_phases))
    {
      photon_beam_trace(map, &q, lo, hi);
    }
#  else
    const float3 A = P + D * lo;
    const float3 B = P + D * hi;
    const int k_begin = photon_grid_coord((fminf(A.x, B.x) - r) * inv);
    const int k_end = photon_grid_coord((fmaxf(A.x, B.x) + r) * inv);
    for (int k = k_begin; k <= k_end; k++) {
      const float x0 = float(k) / inv - r;
      const float x1 = float(k + 1) / inv + r;
      const float ta = (x0 - P.x) / D.x;
      const float tb = (x1 - P.x) / D.x;
      const float t0 = fmaxf(fminf(ta, tb), lo);
      const float t1 = fminf(fmaxf(ta, tb), hi);
      if (!(t0 <= t1)) {
        continue;
      }
      const float3 Q0 = P + D * t0;
      const float3 Q1 = P + D * t1;
      const int3 cell_lo = photon_grid_cell(min(Q0, Q1) - r3, inv);
      const int3 cell_hi = photon_grid_cell(max(Q0, Q1) + r3, inv);
      for (int z = cell_lo.z; z <= cell_hi.z; z++) {
        for (int y = cell_lo.y; y <= cell_hi.y; y++) {
          const int3 cell = photon_axis_restore(make_int3(k, y, z), axis);
          const uint slot = photon_grid_slot(cell, map->volume_table_mask);
          const uint begin = map->volume_cell_start[slot];
          const uint end = map->volume_cell_start[slot + 1];
          for (uint i = begin; i < end; i++) {
            const ccl_global KernelPhoton &photon = map->volume_photons[i];
            const float3 photon_P = float3(photon.P);
            const int3 photon_cell = photon_grid_cell(photon_P, inv);
            if (photon_cell.x != cell.x || photon_cell.y != cell.y || photon_cell.z != cell.z) {
              continue;
            }
            const float3 d = photon_P - ray->P;
            const float t_photon = dot(d, ray->D);
            if (t_photon < lo || (walk_end ? t_photon > hi : t_photon >= hi) ||
                len_squared(d - ray->D * t_photon) > map->radius_sq)
            {
              continue;
            }
            if (!photon_gather_bounces_allow(
                    kg, map, &camera, photon_record_meta(photon), PHOTON_RECEIVER_VOLUME))
            {
              continue;
            }
            Spectrum T_photon = T_lo;
            for (int j = 0; j < n && walk_t[j] < t_photon; j++) {
              T_photon = walk_T[j];
            }
            if (is_zero(T_photon)) {
              continue;
            }
            /* sigma_s and the phase functions at the photon's projection. */
            sd.P = ray->P + ray->D * t_photon;
            volume_shader_eval<false>(kg, state, &sd, visibility, path_flag);
            if (!(sd.runtime_flag & SR_SCATTER)) {
              continue;
            }
            Spectrum sigma_s = zero_spectrum();
            for (int j = 0; j < sd.num_closure; j++) {
              if (CLOSURE_IS_VOLUME(sd.closure[j].type)) {
                sigma_s += sd.closure[j].weight;
              }
            }
            ShaderVolumePhases phases;
            volume_shader_copy_phases(&phases, &sd);
            BsdfEval phase_eval;
            bsdf_eval_init(&phase_eval, zero_spectrum());
            _volume_shader_phase_eval_mis(
                &sd, &phases, float3(photon.wi), nullptr, &phase_eval, 0.0f, 0.0f);
            const Spectrum term = T_photon * sigma_s * bsdf_eval_sum(&phase_eval) *
                                  rgb_to_spectrum(float3(photon.power));
            photon_gather_sum_add(&L, term);
            if (use_passes && passes.lightgroups) {
              photon_gather_lightgroup_add(kg, &passes, map, photon.light_flags, term);
            }
          }
        }
      }
    }
#  endif
    lo = hi;
    if (n > 0) {
      T_lo = walk_T[n - 1];
    }
  }

#  ifdef __KERNEL_OPTIX__
  /* The segment's shader data as stock's integration left it. */
  const bool cache_miss = (sd.runtime_flag & SR_CACHE_MISS) != 0;
  photon_shader_data_head_copy(segment_sd, saved);
  if (cache_miss) {
    /* The walk or a chunk's phase functions missed the image cache: nothing written, and the
     * segment is shaded again (it writes stock's light then, volume_integrate_null_scattering()). */
    segment_sd->runtime_flag |= SR_CACHE_MISS;
    return;
  }
  const PhotonGatherSum L = q.L;
#  endif
  const uint32_t pass_flag = (path_flag & PATH_RAY_ANY_PASS) ? path_flag :
                                                               (path_flag | PATH_RAY_VOLUME_PASS);
  photon_gather_write(kg,
                      state,
                      map,
                      path_flag,
                      pass_flag,
                      throughput,
                      photon_gather_sum_get(&L) * map->inv_kernel_area,
#  ifdef __PHOTON_CLASS_RULE__
                      zero_spectrum(),
#  endif
                      &passes,
                      buffer);
}
#endif

#ifdef __PHOTON_SPLIT__
/* M3.13.T3-D (D130): the one-class split (kernel/integrator/photon_split_types.h). Only in the
 * split copies, whose traces run only with CYCLES_PHOTON_SPLIT on: every other
 * copy compiles the trace's text of before the split. */

ccl_device_inline float photon_split_lum(const Spectrum s)
{
  const float3 c = spectrum_to_rgb(s);
  return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

/* The event's cell of a sample at P: the lowest caster whose cone from P (outside its sphere)
 * holds the direction of a broad, not delta-weighted reflection; -1 for any other sample.
 * `r_inside`: P lies inside some caster's sphere. */
ccl_device_inline int photon_split_cell(const ccl_private KernelPhotonEmit *emit,
                                        const float3 P,
                                        const int label,
                                        const bool delta_weight,
                                        const float3 wo,
                                        ccl_private bool *r_inside)
{
  if (!(label & LABEL_REFLECT) || (label & (LABEL_TRANSPARENT | LABEL_SINGULAR)) || delta_weight)
  {
    return -1;
  }
  const float3 D = normalize(wo);
  for (int k = 0; k < emit->num_casters; k++) {
    const PhotonAimCone cone = photon_aim_cone(emit, k, P, 0.0f, true);
    if (cone.cos_angle <= -1.0f) {
      *r_inside = true;
      continue;
    }
    if (cone.solid_angle > 0.0f && photon_aim_cone_contains(&cone, D)) {
      return k;
    }
  }
  return -1;
}

/* The cell of the sample that rand_bsdf gives at sd, drawn as the trace draws it. */
ccl_device int photon_split_sample_cell(KernelGlobals kg,
                                        ccl_private ShaderData *sd,
                                        const ccl_private KernelPhotonEmit *emit,
                                        const float3 rand_bsdf)
{
  float3 rand = rand_bsdf;
  const ccl_private ShaderClosure *sc = surface_shader_bsdf_bssrdf_pick(sd, &rand);
  if (!CLOSURE_IS_BSDF(sc->type) || CLOSURE_IS_RAY_PORTAL(sc->type)) {
    return -1;
  }
  BsdfEval eval ccl_optional_struct_init;
  float3 wo ccl_optional_struct_init;
  float pdf = 0.0f;
  float2 roughness = make_float2(1.0f, 1.0f);
  float eta = 1.0f;
  const bool split_sharp = photon_shader_has_sharp(sd);
  const int label = photon_bsdf_sample_closure(
      kg, sd, sc, rand, split_sharp, &eval, &wo, &pdf, &roughness, &eta);
  if (pdf == 0.0f || bsdf_eval_is_zero(&eval)) {
    return -1;
  }
  const bool sharp = split_sharp && !(label & LABEL_SINGULAR) && photon_closure_is_sharp(sc);
  const bool delta_weight = (label & LABEL_SINGULAR) || sharp;
  bool inside = false;
  return photon_split_cell(emit, sd->P, label, delta_weight, wo, &inside);
}

/* A, the vertex's reflecting closures' pick weights, at most one. */
ccl_device_inline float photon_split_albedo(const ccl_private ShaderData *sd)
{
  float sum = 0.0f;
  for (int i = 0; i < sd->num_closure; i++) {
    const ClosureType type = sd->closure[i].type;
    if (CLOSURE_IS_BSDF_DIFFUSE(type) || CLOSURE_IS_BSDF_GLOSSY(type)) {
      sum += sd->closure[i].sample_weight;
    }
  }
  return fminf(sum, 1.0f);
}

/* rho_k: the mean start density of the photons aimed at caster k, in the measure of the photon's
 * own start, over that start's density. The aimed density's mean over k's domain is the integral
 * of q^2 over that of q: 1 / (the domains' total measure) unguided, and from k's table under
 * Guiding (equal-measure cells). The photons aimed at k are taken to have the photon's own
 * unaimed density. Only at events, so the loop over the cells is rare. */
ccl_device float photon_split_rho(KernelGlobals kg,
                                  const ccl_private KernelPhotonEmit *emit,
                                  const ccl_private PhotonLight *light,
                                  const int k)
{
  if (light->split_mode == PHOTON_SPLIT_MODE_NONE || !(light->split_pdf > 0.0f) ||
      !(light->split_total > 0.0f))
  {
    return 1.0f;
  }
  const float a = light->aim_probability;
  const float total = light->split_total;
  float q_mean = 1.0f / total;
#  ifdef __PHOTON_GUIDE__
  if (light->guide_emitter >= 0 && emit->guide_trained[light->guide_emitter]) {
    /* The measure of each caster's domain, from the photon's own start. */
    float measure[PHOTON_MAX_CASTERS];
    if (light->split_mode == PHOTON_SPLIT_MODE_CONE) {
      PhotonAimCone cones[PHOTON_MAX_CASTERS];
      photon_aim_cones(emit, light->P, light->split_grow, a < 1.0f, cones);
      for (int j = 0; j < emit->num_casters; j++) {
        measure[j] = photon_guide_cone_tabled(&cones[j]) ? cones[j].solid_angle : 0.0f;
      }
    }
    else if (light->split_mode == PHOTON_SPLIT_MODE_DISK) {
      for (int j = 0; j < emit->num_casters; j++) {
        measure[j] = M_PI_F * sqr(emit->casters[j].radius);
      }
    }
    else {
      PhotonAreaAimFrame frame;
      photon_area_aim_frame(&kernel_data_fetch(lights, light->id), light->split_grow, &frame);
      for (int j = 0; j < emit->num_casters; j++) {
        float4 box;
        measure[j] = photon_area_aim_box(emit, &frame, j, &box);
      }
    }
    const ccl_global float *weight = emit->guide_weight + light->guide_emitter * emit->num_casters;
    float total_weight = 0.0f;
    for (int j = 0; j < emit->num_casters; j++) {
      if (measure[j] > 0.0f) {
        total_weight += weight[j];
      }
    }
    const float beta = (total_weight > 0.0f) ? emit->guide_beta : 0.0f;
    if (beta > 0.0f && measure[k] > 0.0f) {
      const ccl_global KernelPhotonGuideTable *table = emit->guide_tables +
                                                       light->guide_emitter * emit->num_casters +
                                                       k;
      const float scale = beta * weight[k] / (total_weight * measure[k]);
      const float uniform = (1.0f - beta) / total;
      float sum = 0.0f;
      float sum_sq = 0.0f;
      for (int c = 0; c < PHOTON_GUIDE_CELLS; c++) {
        const float q = scale * table->density[c] + uniform;
        sum += q;
        sum_sq += q * q;
      }
      if (sum > 0.0f) {
        q_mean = sum_sq / sum;
      }
    }
  }
#  endif
  return (light->split_own + a * q_mean) / light->split_pdf;
}

/* After the trace's own closure sample at a surface vertex (sd still the photon's shading): a
 * parent tests for its event at its first scattering vertex and counts the left-out candidates; a
 * child marks its event step, whose realized weight photon_split_weight() records. */
ccl_device void photon_split_surface_sample(ccl_private PhotonSplitPath *split,
                                            KernelGlobals kg,
                                            const ccl_private ShaderData *sd,
                                            const ccl_private KernelPhotonEmit *emit,
                                            const ccl_private PhotonLight *light,
                                            const int light_index,
                                            const int step,
                                            const bool scattered,
                                            const int label,
                                            const bool delta_weight,
                                            const float3 wo,
                                            const Spectrum throughput,
                                            const int num_stored)
{
  if (split == nullptr || (label & LABEL_TRANSPARENT)) {
    return;
  }
  split->pending = 0;
  if (split->child >= 0) {
    split->pending = (step == split->event_step) ? 1 : 0;
    if (split->pending) {
      split->records_before = num_stored;
    }
    return;
  }
  const bool broad_reflect = (label & LABEL_REFLECT) && !delta_weight;
  if (scattered) {
    /* A later vertex: counted where every vertex before was a broad reflection. */
    if (split->event || !split->all_broad) {
      return;
    }
    if (!broad_reflect) {
      split->all_broad = 0;
      return;
    }
    bool inside = false;
    if (photon_split_cell(emit, sd->P, label, delta_weight, wo, &inside) >= 0) {
      split->left_later++;
    }
    return;
  }
  split->all_broad = broad_reflect ? 1 : 0;
  if ((label & LABEL_TRANSMIT) && (label & LABEL_DIFFUSE)) {
    split->left_translucent++;
    return;
  }
  bool inside = false;
  const int k = photon_split_cell(emit, sd->P, label, delta_weight, wo, &inside);
  if (k < 0) {
    if (inside && broad_reflect) {
      split->left_inside++;
    }
    return;
  }
  const float albedo = photon_split_albedo(sd);
  const float t = photon_split_lum(throughput);
  const float rho = photon_split_rho(kg, emit, light, k);
  const float h = rho * albedo * t;
  if (!(h >= PHOTON_SPLIT_H_MIN)) {
    split->left_light++;
    return;
  }
  split->event = 1;
  split->step = step;
  split->caster = k;
  split->light = light_index;
  split->records_before = num_stored;
  split->h = h;
  split->rho = rho;
  split->albedo = albedo;
  split->t = t;
  split->n_want = photon_split_n_want(h);
  split->pending = 1;
}

/* The realized weight of the event's bounce, of a parent or a child, and the power it carries on
 * from there (`power_before`: its power on arrival). */
ccl_device_inline void photon_split_weight(ccl_private PhotonSplitPath *split,
                                           const Spectrum weight,
                                           const Spectrum power_before)
{
  if (split != nullptr && split->pending) {
    split->pending = 0;
    split->weight = photon_split_lum(weight);
    split->power = photon_split_lum(power_before * weight);
  }
}

/* A volume scatter: the first scattering vertex is left out (counted). */
ccl_device_inline void photon_split_volume_scatter(ccl_private PhotonSplitPath *split,
                                                   const bool scattered)
{
  if (split != nullptr && split->child < 0 && !scattered) {
    split->left_volume++;
    split->all_broad = 0;
  }
}

/* Before the closure pick at a child's event step: checks that the parent's numbers give the event
 * (else a prefix mismatch, a defect), then draws the child's own sample in the same cell by
 * rejection with independent hashed numbers (else the parent's sample). Returns true
 * for a child that needs its own random stream after shading. */
ccl_device bool photon_split_child_redraw(ccl_private PhotonSplitPath *split,
                                          KernelGlobals kg,
                                          ccl_private ShaderData *sd,
                                          const ccl_private KernelPhotonEmit *emit,
                                          const int step,
                                          const uint photon_index,
                                          ccl_private float3 *rand_bsdf)
{
  if (split == nullptr || split->child < 0 || step != split->event_step) {
    return false;
  }
  /* A child starts with mismatch set, so a prefix ending before this step fails too. */
  split->mismatch = 0;
  const int k = split->event_caster;
  if (photon_split_sample_cell(kg, sd, emit, *rand_bsdf) != k) {
    split->mismatch = 1;
  }
  if (split->child == 0) {
    return false;
  }
  const uint key = hash_uint4(emit->seed, emit->pass, photon_index, uint(split->child));
  split->fallback = 1;
  split->attempts = PHOTON_SPLIT_MAX_ATTEMPTS;
  for (int attempt = 0; attempt < PHOTON_SPLIT_MAX_ATTEMPTS; attempt++) {
    const uint h = hash_uint2(key, uint(attempt));
    const float3 rand = make_float3(float(hash_uint2(h, 0u) >> 8) * (1.0f / 16777216.0f),
                                    float(hash_uint2(h, 1u) >> 8) * (1.0f / 16777216.0f),
                                    float(hash_uint2(h, 2u) >> 8) * (1.0f / 16777216.0f));
    if (photon_split_sample_cell(kg, sd, emit, rand) == k) {
      *rand_bsdf = rand;
      split->fallback = 0;
      split->attempts = attempt + 1;
      break;
    }
  }
  return true;
}
#endif /* __PHOTON_SPLIT__ */

/* Trace photon path `photon_index` of the pass described by `emit`. Stores at most
 * PHOTON_MAX_STORED_PER_PATH surface and PHOTON_MAX_VOLUME_STORED_PER_PATH volume photons,
 * `max_photons` in all, and returns how many it stored. A path that has light to store beyond
 * those ends there and sets `*r_capped`, so the caller knows its later light is missing; otherwise
 * `*r_capped` is left as it is. `state` is scratch space for shader evaluation. With Guiding a
 * path that stores photons sets `*r_guide_word` to the word they share (photon_guide_word()); it
 * isn't read otherwise. */
template<bool extended = true>
ccl_device int integrator_photon_trace(KernelGlobals kg,
                                       IntegratorState state,
                                       const ccl_private KernelPhotonEmit *emit,
#ifdef __PHOTON_SPLIT__
                                       const uint path_index,
#  ifdef __KERNEL_GPU__
                                       ccl_private PhotonSplitPath *photon_split_path,
#  endif
#else
                                       const uint photon_index,
#endif
                                       ccl_private KernelPhoton *photons,
                                       const int max_photons,
                                       ccl_private bool *r_capped,
                                       ccl_private uint *r_guide_word)
{
#ifdef __PHOTON_SPLIT__
  /* M3.13.T3-D: keep the parent's stream through shading the event. Only the continuation
   * switches to the child's index (switch_stream below). */
  uint photon_index = path_index;
#endif
  if (emit->num_lights == 0) {
    return 0;
  }

  /* Path state used by shader evaluation: random number seeds and bounce counts. */
  INTEGRATOR_STATE_WRITE(state, path, sample) = emit->pass;
  INTEGRATOR_STATE_WRITE(state, path, rng_pixel) = hash_uint2(photon_index, emit->seed);
  INTEGRATOR_STATE_WRITE(state, path, rng_offset) = PRNG_BOUNCE_NUM;
  INTEGRATOR_STATE_WRITE(state, path, flag) = PATH_RAY_FLAG_NONE;
  INTEGRATOR_STATE_WRITE(state, path, visibility) = PATH_RAY_VISIBILITY_NONE;
  INTEGRATOR_STATE_WRITE(state, path, bounce) = 0;
  INTEGRATOR_STATE_WRITE(state, path, diffuse_bounce) = 0;
  INTEGRATOR_STATE_WRITE(state, path, glossy_bounce) = 0;
  INTEGRATOR_STATE_WRITE(state, path, transmission_bounce) = 0;
  INTEGRATOR_STATE_WRITE(state, path, transparent_bounce) = 0;
  INTEGRATOR_STATE_WRITE(state, path, volume_bounce) = 0;
  INTEGRATOR_STATE_WRITE(state, path, throughput) = one_spectrum();

  /* Pick an emitter, mostly in proportion to its estimated power (see
   * PhotonCausticsPass::update_lights()). */
  const float rand_light = photon_rng_1D(emit, photon_index, PHOTON_RNG_LIGHT);
  const int light_index = photon_cdf_pick(emit->light_cdf, emit->num_lights, rand_light);
#ifdef __PHOTON_GUIDE__
  float light_pdf = emit->light_cdf[light_index + 1] - emit->light_cdf[light_index];
#else
  const float light_pdf = emit->light_cdf[light_index + 1] - emit->light_cdf[light_index];
#endif
  if (light_pdf <= 0.0f) {
    return 0;
  }
#ifdef __PHOTON_GUIDE__
  /* Guiding's cost term (PhotonCausticsPass::guide_update()): only the share guide_keep of the
   * paths is traced, each with 1 / guide_keep of the power, so that trained emission, which stores
   * more photons a path, costs what the unguided emission did. One until an emitter is trained. */
  if (emit->guide_keep < 1.0f) {
    if (hash_uint3_to_float(photon_index, emit->seed, 0x6b656570) >= emit->guide_keep) {
      return 0;
    }
    light_pdf *= emit->guide_keep;
  }
#endif
  const int light_id = emit->light_ids[light_index];

  PhotonLight light;
  light.aim_probability = emit->light_aim_probability[light_index];
  light.is_delta = false;
  light.is_distant = false;
  light.soft_falloff = false;
  light.is_world = (light_index == emit->world_emitter);
  light.is_mesh = !light.is_world && (light_id < 0);
  light.prim = PRIM_NONE;
  light.u = 0.0f;
  light.v = 0.0f;
  light.leaves_back = false;
  light.via_portal = false;
  light.time = photon_time_sample(kg, emit, photon_index);
#ifdef __PHOTON_SPLIT__
  photon_split_note_start(&light, PHOTON_SPLIT_MODE_NONE, 0.0f, 0.0f, 0.0f, 0.0f);
#endif
#ifdef __PHOTON_GUIDE__
  /* Guiding: the path's emitter, and its word until it leaves inside an aim domain. */
  light.guide_emitter = (emit->guide_num_emitters > 0) ? emit->guide_slot[light_index] : -1;
  light.guide_word = (light.guide_emitter >= 0) ? photon_guide_word_outside(light.guide_emitter) :
                                                  PHOTON_GUIDE_NONE;
#  ifdef __KERNEL_GPU__
  /* The raygen program set PHOTON_GUIDE_NONE for a path that ends before this. On the GPU `state`
   * is the thread's launch index (kernel_photon.cu). */
  light.guide_thread = uint(state);
  if (light.guide_emitter >= 0) {
    photon_guide_gpu_word_store(light.guide_thread, light.guide_word);
  }
#  endif
#endif
  /* The kinds of camera ray that can carry the light of the first segment (PhotonRayKind). */
  const uint kind_volume = photon_kind_volume(kg);
  uint light_kinds = PHOTON_KINDS_ALL | kind_volume;

  Ray ray ccl_optional_struct_init;
  Spectrum power;
  if (light.is_world) {
    /* A BSDF-sampled ray that leaves the scene gets the world's light if the world is visible to
     * its type, which is tested as a lamp's (integrator_eval_background_shader()). Light sampling
     * reaches it only through its background light, which has the same ray visibility
     * (BackgroundLight::copy_to_kernel()), Multiple Importance always, and a shadow ray. */
    light.id = emit->world_light;
    light.is_distant = true;
    light.shader_at_vertex = false;
    light.shader_flags = kernel_data.background.surface_shader & SHADER_EXCLUDE_ANY;
    light.object = OBJECT_NONE;
    light.shadow_linked = false;
    light_kinds = PHOTON_KINDS_BOUNCE | kind_volume;
    if (kernel_data.background.use_mis && light.id != LAMP_NONE) {
      const ccl_global KernelLight *klight = &kernel_data_fetch(lights, light.id);
      light.shader_flags |= SHADER_USE_MIS | (klight->shader_id & SHADER_CAST_SHADOW);
      light.object = klight->object_id;
      light.shadow_linked = photon_light_is_shadow_linked(kg, klight->object_id);
      light_kinds |= PHOTON_KIND_SHADOW;
    }
    else {
      light.id = LAMP_NONE;
    }
    if (!photon_emit_world<extended>(
            kg, state, emit, photon_index, &light, light_pdf, &ray, &power))
    {
      return 0;
    }
  }
  else if (light.is_mesh) {
    const ccl_private KernelPhotonMeshEmitter *emitter = &emit->mesh_emitters[~light_id];
    light.id = LAMP_NONE;
    light.object = emitter->object;
    light.shader_flags = photon_mesh_light_shader_flags(kg, emitter->object);
    light.shadow_linked = photon_light_is_shadow_linked(kg, emitter->object);
    light.shader_at_vertex = false;
    if (!photon_emit_mesh_light(kg, emit, photon_index, emitter, &light, light_pdf, &ray, &power))
    {
      return 0;
    }
    /* A BSDF-sampled ray hits the triangle if its kind sees the emitter's object; light sampling
     * reaches it only from a side with multiple importance. */
    light_kinds = photon_bounce_kinds_seeing(kg, emitter->object);
    if (light.shader_flags & SHADER_USE_MIS) {
      light_kinds |= PHOTON_KIND_SHADOW;
    }
    if (!light_kinds) {
      return 0;
    }
  }
  else {
    const ccl_global KernelLight *klight = &kernel_data_fetch(lights, light_id);
    light.id = light_id;
    /* The light's own flags, also for a Caustics Only light (M3.T8-C): its photons are traced as
     * for any light. */
    light.shader_flags = klight->photon_shader_id;
    light.object = klight->object_id;
    light.shadow_linked = photon_light_is_shadow_linked(kg, klight->object_id);
    Spectrum constant_emission;
    light.shader_at_vertex = !surface_shader_constant_emission(
        kg, klight->shader_id, &constant_emission);

    if (klight->type == LIGHT_AREA) {
      /* A collimated area light is a delta in direction, as a point light of radius 0 is in
       * position: camera paths can't hit it through a mirror, and photons give its caustics. */
      light.is_delta = (klight->area.tan_half_spread < PHOTON_SPREAD_COLLIMATED);
      if (!photon_emit_area_light(kg, state, emit, photon_index, &light, light_pdf, &ray, &power))
      {
        return 0;
      }
    }
    else if (klight->type == LIGHT_POINT || klight->type == LIGHT_SPOT) {
      light.is_delta = (klight->spot.radius == 0.0f);
      light.soft_falloff = !light.is_delta && !klight->spot.is_sphere;
      if (!photon_emit_point_light(kg, state, emit, photon_index, &light, light_pdf, &ray, &power))
      {
        return 0;
      }
    }
    else if (klight->type == LIGHT_SUN) {
      light.is_delta = (klight->sun.angle == 0.0f);
      light.is_distant = true;
      if (!photon_emit_sun_light<extended>(
              kg, state, emit, photon_index, &light, light_pdf, &ray, &power))
      {
        return 0;
      }
    }
    else {
      /* The world emits as its own emitter (photon_emit_world()), not as its background light. */
      return 0;
    }
  }
  if constexpr (extended) {
    /* B13 item 5: only skip empty space. Even a transparent or volume boundary
     * upstream needs the full path, with the original origin and shutter time. */
    if (light.is_distant && light.aim_probability != 0.0f && light.precise_start) {
      Ray back = ray;
      back.P = light.P;
      back.D = -ray.D;
      back.tmax = dot(ray.P - back.P, back.D);
      const uint visibility = PHOTON_TRACE_VISIBILITY |
                              (kind_volume ? uint(PATH_RAY_VISIBILITY_VOLUME_SCATTER) : 0u);
      Intersection upstream ccl_optional_struct_init;
      if (back.tmax > 0.0f && !scene_intersect(kg, &back, visibility, &upstream)) {
        ray.P = back.P;
      }
    }
  }
  light.P = ray.P;
  light.D = ray.D;

#ifdef __KERNEL_OPTIX__
  if (photon_gpu_batch()->sort_keys != nullptr) {
    /* A key launch of the sorted megakernel ends here (KernelPhotonBatch::sort_keys). */
    photon_gpu_sort_key_store(kg,
                              emit,
                              photon_index,
                              light_index,
                              light_id,
                              light.is_world,
                              light.is_mesh,
                              ray.P,
                              ray.D);
    return 0;
  }
#endif

#ifdef __VOLUME__
  /* Volumes (see the top). Scenes without volumes do no stack work. */
  const bool use_volumes = (kernel_data.kernel_features & KERNEL_FEATURE_VOLUME);
  IntegratorShadowState volume_state = photon_volume_state(state);
  if (use_volumes) {
    INTEGRATOR_STATE_WRITE(volume_state, shadow_path, rng_pixel) = hash_uint2(photon_index,
                                                                              emit->seed);
    INTEGRATOR_STATE_WRITE(volume_state, shadow_path, sample) = emit->pass;
    photon_volume_stack_init(kg,
                             state,
                             volume_state,
                             ray.P,
                             ray.time,
                             !light.is_distant && emit->light_volume_init[light_index]);
    if (light.is_mesh) {
      const int shader = kernel_data_fetch(tri_shader, light.prim) & SHADER_MASK;
      if (kernel_data_fetch(shaders, shader).flags & SD_HAS_VOLUME) {
        photon_volume_stack_set_emitter(kg, volume_state, light.object, shader, light.leaves_back);
      }
    }
    if (light.is_distant && kernel_data.background.volume_shader != SHADER_NONE) {
      /* Stock's shadow ray to a sun or the world, and a ray that leaves the scene, run through
       * the world's volume to infinity. Photons start outside the scene's bounds, so they get
       * the part beyond their start point here, by the same function: a homogeneous world volume
       * lets nothing through in the channels it attenuates, so mostly no photons. */
      Ray outward = ray;
      outward.D = -ray.D;
      outward.tmin = 0.0f;
      power *= photon_volume_transmittance(kg, volume_state, &outward, FLT_MAX, -1, nullptr);
      if (is_zero(power)) {
        return 0;
      }
    }
  }
#endif

  /* Throughput relative to the emitted power: through every closure, and through only the
   * closures that the caustics cut keeps on camera paths. */
  Spectrum throughput = one_spectrum();
  Spectrum throughput_kept = one_spectrum();
  /* And what a camera path with the cut gets of it when it arrives at the photon's last vertex by
   * a glossy or transmission ray after a diffuse bounce: no cut at that vertex, the cut again
   * after every diffuse bounce beyond it, and no gather. The kept throughput continues from this
   * one where the cut leaves a closure that isn't sampled as diffuse (SVM hair, OSL's
   * reflection(), refraction() and phong_ramp()): a camera path that bounces off one goes on
   * without the cut, so path tracing keeps that light and photons must not store it. */
  Spectrum throughput_uncut = one_spectrum();
  /* And what a camera path gets of it when it leaves the photon's next store by a rough
   * reflection lobe (M3.IQF): it arrives at the photon's last scattering vertex with the cut, and
   * finds there everything that vertex sends through its kept closures, by gathers there or
   * beyond and by path tracing: the full throughput up to that vertex times its kept weight, then
   * the kept weights of the transparent crossings after it. Before any scattering, and after a
   * volume scatter (the camera's segment gathers and scatters all of that light), the full one.
   * At a store throughput - throughput_cont is the direct part, gathered by a rough lobe too;
   * throughput_cont - throughput_kept the rest (see the store). */
  Spectrum throughput_cont = one_spectrum();
#ifdef __PHOTON_CLASS_RULE__
  /* M3.11.T1: whether no scattering vertex so far was broad (KernelPhoton::caustic_direct),
   * copied into each surface record at its store. */
  bool caustic_direct = true;
#endif
#ifdef __PHOTON_SPLIT__
  /* After shading the event, a child draws its own wavelength only if still unsampled. */
  float rand_wavelength = photon_rng_1D(emit, photon_index, PHOTON_RNG_WAVELENGTH);
#else
  const float rand_wavelength = photon_rng_1D(emit, photon_index, PHOTON_RNG_WAVELENGTH);
#endif
  bool spectral = false;

  int num_stored = 0;
  int num_stored_volume = 0;
  int bounce = 0;
  int diffuse_bounce = 0;
  int glossy_bounce = 0;
  int transmission_bounce = 0;
  int transparent_bounce = 0;
  /* Whether the photon has scattered off a surface (transparent pass-through doesn't count). */
  bool scattered = false;
  /* Casters: Selected: whether the photon has left a caster surface by a glossy, transmission or
   * transparent bounce. */
  bool via_caster = false;
  /* For the gather (KernelPhoton): the scattering bounces after the first, by kind, the
   * transparent ones (volume boundaries don't count, as for camera paths) and PhotonFlag bits. */
  int record_diffuse = 0;
  int record_glossy = 0;
  int record_transmission = 0;
  int record_transparent = 0;
  int record_volume = 0;
  uint record_flags = light.is_mesh ? uint(PHOTON_FLAG_MESH_EMITTER) :
                                      (light.is_world ? uint(PHOTON_FLAG_WORLD) : 0u);
  /* The kinds of camera ray that can carry the light of the current segment (PhotonRayKind). */
  uint kinds = light_kinds;
  /* With Volume Caustics a camera path's Volume Scatter ray is a kind too (V), so photons also
   * find objects only that ray sees (M3.GF, gate review A-n6); the kinds decide which interact. */
  const uint trace_visibility = PHOTON_TRACE_VISIBILITY |
                                (photon_kind_volume(kg) ? uint(PATH_RAY_VISIBILITY_VOLUME_SCATTER) :
                                                          0u);

  for (int step = 0; step < PHOTON_MAX_PATH_STEPS; step++) {
    /* A degenerate sample can make the throughput non-finite; such a photon can't store anything
     * that makes sense any more. */
    if (!isfinite_safe(throughput) || !isfinite_safe(throughput_kept)) {
      break;
    }

    Intersection isect ccl_optional_struct_init;
    const bool hit = scene_intersect(kg, &ray, trace_visibility, &isect);

#ifdef __VOLUME__
    if (use_volumes) {
      /* The segment's transmittance, or with Volume Caustics in volumes that scatter (or a stack
       * with a heterogeneous one, where one can scatter) the weight of passing or of scattering in
       * it, for the kept throughput as for the full one: the cut doesn't touch volumes. */
      Spectrum volume_weight;
      PhotonVolumeScatter scatter;
      const PhotonVolumeEvent event = photon_volume_sample(
          kg,
          volume_state,
          emit,
          photon_index,
          step,
          &ray,
          hit ? isect.t : FLT_MAX,
          (fabs(throughput) + fabs(throughput_kept)) * fabs(power),
          &volume_weight,
          &scatter);
      if (event == PHOTON_VOLUME_DIM) {
        if (!hit) {
          break;
        }
        volume_weight = photon_volume_transmittance(kg, volume_state, &ray, isect.t, step, emit);
      }
      if (is_zero(volume_weight)) {
        break;
      }
      throughput *= volume_weight;
      throughput_kept *= volume_weight;
      throughput_uncut *= volume_weight;
      throughput_cont *= volume_weight;

      if (event == PHOTON_VOLUME_SCATTER) {
        /* A camera path that scatters here reaches the photon's previous vertex by a Volume
         * Scatter ray, on the light segment also by light sampling's shadow ray. */
        if (!(kinds & (scattered ? uint(PHOTON_KIND_VOLUME) :
                                   uint(PHOTON_KIND_VOLUME | PHOTON_KIND_SHADOW))))
        {
          break;
        }
        /* A volume photon: the light that the cut takes from camera paths, as at a surface,
         * without the scattering coefficient, which the gather takes from the camera's segment
         * (photon_volume_gather()). With Casters: Selected only light that has left a caster;
         * only in volumes that receive (photon_volume_stack_receives()). Not stored if no camera
         * path that scatters here could use it (Volume Bounces 0). */
        const float3 P = ray.P + ray.D * scatter.t;
        /* Where no cut made the kept throughput another the two still differ by rounding (the
         * CPU's contracted multiply-adds), by about 1e-7 of the throughput: such a photon carries
         * no caustic, and isn't stored, by one rule on both devices (PHOTON_VOLUME_RESIDUE). */
        const Spectrum caustic_share = throughput - throughput_kept;
        Spectrum caustic = (reduce_max(fabs(caustic_share)) >
                            PHOTON_VOLUME_RESIDUE * reduce_max(fabs(throughput))) ?
                               caustic_share * power :
                               zero_spectrum();
        /* Within the pass's budget: stored with probability volume_store_probability, its power
         * divided by it. */
        const float store_probability = emit->volume_store_probability;
        if (store_probability < 1.0f) {
          caustic = (hash_uint3_to_float(photon_index, uint(step), emit->seed ^ 0x2545f491) <
                     store_probability) ?
                        caustic / store_probability :
                        zero_spectrum();
        }
        const float3 caustic_rgb = spectrum_to_rgb(caustic);
        /* The caustic bounce limits passed at the photon's last bounce (photon_trace_bounces_allow())
         * and a scatter adds neither a glossy nor a transmission bounce. */
        if ((!emit->casters_selected || via_caster) && !is_zero(caustic) &&
            isfinite_safe(caustic_rgb) && isfinite_safe(P) &&
            photon_volume_stack_receives(kg, volume_state) &&
            photon_path_bounces_allow(kg,
                                      1 + record_diffuse + record_glossy + record_transmission +
                                          record_volume,
                                      record_diffuse,
                                      record_glossy,
                                      record_transmission,
                                      record_volume + 1))
        {
          if (num_stored_volume == PHOTON_MAX_VOLUME_STORED_PER_PATH || num_stored == max_photons)
          {
            *r_capped = true;
            break;
          }
#  ifdef __KERNEL_OPTIX__
          KernelPhoton gpu_photon;
          ccl_private KernelPhoton &photon = gpu_photon;
          const int store_index = num_stored++;
#  else
          ccl_private KernelPhoton &photon = photons[num_stored++];
#  endif
          num_stored_volume++;
          photon.P = P;
          photon.N = zero_float3();
          photon.wi = -ray.D;
          photon.power = caustic_rgb;
          photon.diffuse_bounce = photon_count_saturate(record_diffuse);
          photon.glossy_bounce = photon_count_saturate(record_glossy);
          photon.transmission_bounce = photon_count_saturate(record_transmission);
          photon.transparent_bounce = photon_count_saturate(record_transparent);
          photon.volume_bounce = photon_count_saturate(record_volume);
          photon.no_glossy_receiver = 0;
          photon.direct = 0;
#  ifdef __PHOTON_CLASS_RULE__
          /* Volume Caustics' light stays in the denoised part (M3.11.T1). */
          photon.caustic_direct = 0;
#  endif
#  if defined(__PHOTON_GUIDE__) && !defined(__KERNEL_GPU__)
          *r_guide_word = light.guide_word;
#  endif
          photon.light_flags = (uint(light.is_mesh ? light.object : light.id) &
                                PHOTON_LIGHT_MASK) |
                               ((record_flags | PHOTON_FLAG_VOLUME) << PHOTON_LIGHT_BITS);
#  ifdef __KERNEL_OPTIX__
          /* With a Light Path node in a volume here the beam takes the camera's scattering
           * coefficient, as the CPU's gather does: not the photon's in its power. */
          const bool camera_sigma = photon_volume_stack_has_light_path(kg, volume_state);
          if (camera_sigma) {
            photon.light_flags |= uint(PHOTON_FLAG_VOLUME_CAMERA_SIGMA) << PHOTON_LIGHT_BITS;
          }

#    ifdef __PHOTON_SPLIT__
          if (photon_split_store(photon_split_path, photon, store_index)) {
            photon_gpu_store_volume(emit,
                                    photon_split_path->slot,
                                    store_index - photon_split_path->skip,
                                    photon,
                                    camera_sigma ? one_spectrum() : scatter.sigma_s,
                                    scatter.g_bits);
          }
#    else
          photon_gpu_store_volume(emit,
                                  photon_index,
                                  store_index,
                                  photon,
                                  camera_sigma ? one_spectrum() : scatter.sigma_s,
                                  scatter.g_bits);
#    endif
#  endif
        }
        if (is_zero(scatter.weight)) {
          break;
        }
        if (!scattered) {
          /* The first scattering vertex: camera paths that scatter here reach the light by light
           * sampling and by phase-sampled rays, neither of them if the light's Volume Scatter ray
           * visibility is off; a Soft Falloff light and a shader that isn't constant are
           * evaluated from here. */
          if (light.shader_flags & SHADER_EXCLUDE_SCATTER) {
            break;
          }
          /* Light linking, with the stack's last volume as the receiver, as stock takes it at a
           * volume scatter. */
          const int receiver = photon_volume_stack_last_object(volume_state);
          if (!light.is_world && receiver != OBJECT_NONE &&
              !light_link_object_match(kg, receiver, light.object))
          {
            break;
          }
          if (!light.via_portal && (light.soft_falloff || light.shader_at_vertex)) {
            Spectrum light_eval;
            float light_t;
            if (!photon_light_connect(kg, state, &light, P, &light_eval, &light_t)) {
              break;
            }
            power *= light_eval;
          }
        }
        else {
          record_volume++;
        }
        /* A camera path leaves the scatter toward wi by a ray that the cut applies to: the uncut
         * throughput continues from the kept one, as at a diffuse vertex. */
        throughput_uncut = scatter.weight * throughput_kept;
        throughput *= scatter.weight;
        throughput_kept *= scatter.weight;
        throughput_cont = throughput;
#ifdef __PHOTON_SPLIT__
        photon_split_volume_scatter(photon_split_path, scattered);
#endif
        scattered = true;
#ifdef __PHOTON_CLASS_RULE__
        /* A volume scatter is a broad vertex (M3.11.T1). */
        caustic_direct = false;
#endif
        /* Every kind carries the next segment, from a point that every ray sees. */
        kinds = PHOTON_KINDS_BOUNCE | kind_volume;
        bounce++;
        if (!photon_trace_bounces_allow<extended>(kg,
                                                  &light,
                                                  record_diffuse,
                                                  record_glossy,
                                                  record_transmission,
                                                  record_volume,
                                                  record_flags) ||
            !photon_russian_roulette(kg,
                                     emit,
                                     photon_index,
                                     step,
                                     bounce,
                                     emit->roulette_ref_volume,
                                     &throughput,
                                     &throughput_kept,
                                     &throughput_uncut,
                                     &throughput_cont))
        {
          break;
        }
        ray.P = P;
        ray.D = scatter.D;
        ray.tmin = 0.0f;
        ray.tmax = FLT_MAX;
        ray.self.object = OBJECT_NONE;
        ray.self.prim = PRIM_NONE;
        continue;
      }
    }
#endif
    if (!hit) {
      break;
    }
    /* Only the segment out of a ray portal starts off its origin. */
    ray.tmin = 0.0f;

    ShaderData sd;
    const float2 pixel = photon_setup_from_ray(kg, &sd, &ray, &isect, emit, zero_float2());
#ifdef __SPECTRAL__
    if (sd.shader_flag & SD_REQUIRES_WAVELENGTH) {
      /* Same wavelength for the whole path, like camera paths. */
      sd.rand_wavelength = rand_wavelength;
    }
#endif

    /* Volume boundaries are passed through. Like camera paths (path_state_volume_next()), not as
     * a transparent bounce: the step limit bounds them. The kinds of camera ray that see the
     * volume object enter or leave its volume here, the others pass it unchanged; if both can
     * carry light, one is picked as at a surface (object ray visibility, see the top). */
    if (sd.shader_flag & SD_HAS_ONLY_VOLUME) {
#ifdef __VOLUME__
      if (use_volumes) {
        const uint seen = kinds & (scattered ? photon_bounce_kinds_seeing(kg, sd.object) :
                                               photon_light_segment_kinds_seeing(
                                                   kg, &light, sd.object, sd.shader));
        bool cross = (seen != 0);
        if (seen && seen != kinds) {
          const float rand_pass = photon_rng_1D(emit, photon_index, PHOTON_RNG_PASS_BASE + step);
          cross = !(rand_pass < 0.5f);
          throughput *= 2.0f;
          throughput_kept *= 2.0f;
          throughput_uncut *= 2.0f;
          throughput_cont *= 2.0f;
        }
        if (cross) {
          kinds = seen;
          volume_stack_enter_exit<true>(kg, volume_state, &sd);
        }
        else {
          kinds &= ~seen;
        }
      }
#endif
      ray.P = sd.P;
      ray.self.object = sd.object;
      ray.self.prim = sd.prim;
      continue;
    }

    INTEGRATOR_STATE_WRITE(state, path, bounce) = bounce;
    INTEGRATOR_STATE_WRITE(state, path, diffuse_bounce) = diffuse_bounce;
    INTEGRATOR_STATE_WRITE(state, path, glossy_bounce) = glossy_bounce;
    INTEGRATOR_STATE_WRITE(state, path, transmission_bounce) = transmission_bounce;
    INTEGRATOR_STATE_WRITE(state, path, transparent_bounce) = transparent_bounce;
    INTEGRATOR_STATE_WRITE(state, path, rng_offset) = PRNG_BOUNCE_NUM * (step + 1);

    /* Shade from the photon's side, as a camera path arriving by a diffuse reflection would
     * without the cut: a diffuse ray without PATH_RAY_PHOTON_CUT, which is what applies the cut
     * while photons render (S1, M3.T8-B; the kernel's caustics switches are off with photons). */
    photon_surface_shader_eval<KERNEL_FEATURE_NODE_MASK_SURFACE>(kg,
                                                                 state,
                                                                 &sd,
                                                                 nullptr,
                                                                 PATH_RAY_VISIBILITY_DIFFUSE,
                                                                 PATH_RAY_REFLECT |
                                                                     PATH_RAY_DIFFUSE_ANCESTOR);
    photon_bssrdf_to_diffuse(&sd);

#ifdef __SPECTRAL__
    if ((sd.runtime_flag & SR_BSDF_HAS_DISPERSION) && !spectral) {
      /* The photon is now monochromatic. */
      const Spectrum weight = dispersion_throughput_weight(kg, rand_wavelength);
      throughput *= weight;
      throughput_kept *= weight;
      throughput_uncut *= weight;
      throughput_cont *= weight;
      spectral = true;
    }
#endif

    /* Store the part of the flux that camera paths with the cut cannot reach. No clamping: after
     * the dispersion switch the throughput can have negative channels (spectral colors lie
     * outside the RGB gamut), and those must average out exactly as they do on camera paths.
     * Non-finite photons are not stored: one would make every gather that finds it non-finite.
     * With Casters: Selected, only light that has left a caster surface by a glossy, transmission
     * or transparent bounce is stored: the caustics of other surfaces drop out, as with the
     * caustics cut alone. In both modes only on objects that receive (decision D62).
     * Stored on surfaces with a diffuse closure and on subsurface surfaces: a camera path gathers
     * at the exit point of its walk, with the diffuse closure stock sets up there
     * (integrate_surface()). Burley subsurface is a diffuse closure here already, as for a camera
     * path after a diffuse bounce (bssrdf_setup()), and Random Walk becomes one
     * (photon_bssrdf_to_diffuse()). Stored on rough reflection lobes too (M3.T8), which a camera
     * path leaves by a glossy ray (PHOTON_KIND_GLOSSY, the record's no_glossy_receiver). */
    const bool has_rough = kernel_data.integrator.photon_rough_threshold > 0.0f &&
                           photon_shader_has_rough(kg, &sd);
    const uint receiver_kinds = PHOTON_KIND_DIFFUSE | PHOTON_KIND_TRANSMIT |
                                (has_rough ? uint(PHOTON_KIND_GLOSSY) : 0u);
    const bool store = (!emit->casters_selected || via_caster) &&
                       !(sd.object_flag & SD_OBJECT_PHOTON_NO_RECEIVE) &&
                       (kinds & receiver_kinds) &&
                       (kernel_data_fetch(objects, sd.object).visibility &
                        PHOTON_RECEIVER_VISIBILITY);
    if (store && (has_rough || photon_shader_has_diffuse(&sd))) {
      /* On a receiver with a rough reflection lobe the caustic is two parts (M3.IQF): the direct
       * part, throughput - throughput_cont, which the rough lobe's share of the gather counts
       * too, and the rest, throughput_cont - throughput_kept, which only the diffuse share does
       * (KernelPhoton::direct). One record if one part carries the light, its bit set if that is
       * the direct one; two at the same point if both do (a vertex before that both reflects
       * light by what the cut removes and passes on a caustic by what it keeps). A part below
       * the rounding residue goes with the other, so the sum stays exact.
       * Both parts belong to the light arriving here, not to how this surface is shaded, so a
       * one-part record carries its bit also where the photon sees no rough lobe (M3.5.GF, gate
       * review A-m1): a Light Path trick can show the camera a rough lobe that the photon, shaded
       * as a diffuse ray, doesn't see, and the camera's gather reads the bit only where it sees
       * one (photon_gather()). Without such a trick the photon's lobes are the camera's, so the
       * bit is read nowhere it wasn't before. A receiver the photon sees without a rough lobe
       * keeps both parts in one record with the bit off: no extra records on diffuse receivers;
       * under the trick the rough lobe then misses that record's direct part (D21's class). */
      Spectrum part[2];
      uint8_t part_direct[2] = {0, 0};
      int num_parts = 1;
      part[0] = (throughput - throughput_kept) * power;
      {
        const Spectrum direct = throughput - throughput_cont;
        const Spectrum rest = throughput_cont - throughput_kept;
        const float residue = PHOTON_DIRECT_RESIDUE * reduce_max(fabs(throughput));
        const bool has_direct = reduce_max(fabs(direct)) > residue;
        const bool has_rest = reduce_max(fabs(rest)) > residue;
        if (has_direct && has_rest) {
          if (has_rough) {
            part[0] = direct * power;
            part[1] = rest * power;
            part_direct[0] = 1;
            num_parts = 2;
          }
        }
        else {
          part_direct[0] = uint8_t(has_direct);
        }
      }
      bool full = false;
      for (int p = 0; p < num_parts; p++) {
        const Spectrum caustic = part[p];
        const float3 caustic_rgb = spectrum_to_rgb(caustic);
        if (is_zero(caustic) || !isfinite_safe(caustic_rgb) || !isfinite_safe(sd.P) ||
            !isfinite_safe(sd.Ng))
        {
          continue;
        }
        if (num_stored - num_stored_volume == PHOTON_MAX_STORED_PER_PATH ||
            num_stored == max_photons)
        {
          /* The caller's buffer is full and this light can't be stored: stop tracing. */
          *r_capped = true;
          full = true;
          break;
        }
#ifdef __KERNEL_OPTIX__
        /* Built here, then written to the batch (photon_gpu_store()). */
        KernelPhoton gpu_photon;
        ccl_private KernelPhoton &photon = gpu_photon;
        const int store_index = num_stored++;
#else
        ccl_private KernelPhoton &photon = photons[num_stored++];
#endif
        photon.P = sd.P;
        photon.N = sd.Ng;
        photon.wi = sd.wi;
        photon.power = caustic_rgb;
        photon.diffuse_bounce = photon_count_saturate(record_diffuse);
        photon.glossy_bounce = photon_count_saturate(record_glossy);
        photon.transmission_bounce = photon_count_saturate(record_transmission);
        photon.transparent_bounce = photon_count_saturate(record_transparent);
        photon.volume_bounce = photon_count_saturate(record_volume);
        /* Whether a glossy ray from here can see this light: also a property of the arriving
         * light (M3.5.GF), read with the direct bit. */
        photon.no_glossy_receiver = uint8_t(!(kinds & PHOTON_KIND_GLOSSY));
        photon.direct = part_direct[p];
#ifdef __PHOTON_CLASS_RULE__
        photon.caustic_direct = uint8_t(caustic_direct);
#endif
#if defined(__PHOTON_GUIDE__) && !defined(__KERNEL_GPU__)
        *r_guide_word = light.guide_word;
#endif
        const uint receiver_flags =
            ((kinds & PHOTON_KIND_DIFFUSE) ? 0u : uint(PHOTON_FLAG_NO_REFLECT_RECEIVER)) |
            ((kinds & PHOTON_KIND_TRANSMIT) ? 0u : uint(PHOTON_FLAG_NO_TRANSMIT_RECEIVER));
        photon.light_flags = (uint(light.is_mesh ? light.object : light.id) & PHOTON_LIGHT_MASK) |
                             ((record_flags | receiver_flags) << PHOTON_LIGHT_BITS);
#ifdef __KERNEL_OPTIX__

#  ifdef __PHOTON_SPLIT__
        if (photon_split_store(photon_split_path, photon, store_index)) {
          photon_gpu_store(
              emit, photon_split_path->slot, store_index - photon_split_path->skip, photon);
        }
#  else
        photon_gpu_store(emit, photon_index, store_index, photon);
#  endif
#endif
      }
      if (full) {
        break;
      }
    }

    /* Object ray visibility: the kinds that see this surface interact with it, the others pass it
     * untouched (see the top). If both can carry light, one is picked with probability 1/2. */
    const uint seen = kinds &
                      (scattered ?
                           photon_bounce_kinds_seeing(kg, sd.object) :
                           photon_light_segment_kinds_seeing(kg, &light, sd.object, sd.shader));
    const uint rest = kinds & ~seen;
    if (rest) {
      /* Interacting carries light if a scattering here can start a segment that some kind sees
       * (on the light segment only at an object the light is linked to, see below), or if the
       * kinds that see the surface can cross it through a transparent closure. */
      const bool scatter_carries = photon_bounce_kinds_seeing(kg, sd.object) &&
                                   (scattered || light.is_world ||
                                    light_link_object_match(kg, sd.object, light.object));
      const bool interact_carries = (sd.runtime_flag & SR_BSDF) &&
                                    (scatter_carries ||
                                     (seen && photon_transparent_pick_pdf(&sd) > 0.0f));
      bool pass = true;
      if (interact_carries) {
        const float rand_pass = photon_rng_1D(emit, photon_index, PHOTON_RNG_PASS_BASE + step);
        pass = (rand_pass < 0.5f);
        throughput *= 2.0f;
        throughput_kept *= 2.0f;
        throughput_uncut *= 2.0f;
        throughput_cont *= 2.0f;
      }
      if (pass) {
        /* Same segment and direction: not a bounce of any kind. */
        kinds = rest;
        ray.P = sd.P;
        ray.self.object = sd.object;
        ray.self.prim = sd.prim;
        continue;
      }
    }

    if (!(sd.runtime_flag & SR_BSDF)) {
      break;
    }

    /* Sample the next direction with Cycles' closure sampling, from the photon's side. */
    float3 rand_bsdf = photon_rng_3D(emit, photon_index, photon_rng_bounce(step, PHOTON_RNG_BSDF));
#ifdef __PHOTON_SPLIT__
    const bool switch_stream = photon_split_child_redraw(
        photon_split_path, kg, &sd, emit, step, photon_index, &rand_bsdf);
#endif
    const ccl_private ShaderClosure *sc = surface_shader_bsdf_bssrdf_pick(&sd, &rand_bsdf);
    if (!CLOSURE_IS_BSDF(sc->type)) {
      /* A BSSRDF, which photon_bssrdf_to_diffuse() leaves none of. */
      break;
    }
    if (CLOSURE_IS_RAY_PORTAL(sc->type)) {
      /* A ray portal: go on from the closure's position along its direction, with the closure's
       * weight over the probability of picking it, as a camera path does
       * (integrate_surface_ray_portal()), and count it as a transparent bounce
       * (path_state_next()). The cut doesn't touch portals and the ray keeps its type, so all
       * throughputs get the same factor. That is the camera path's weight only if the portal at
       * the other end sends back here with the same weight (see the top). */
      const ccl_private RayPortalClosure *pc = (const ccl_private RayPortalClosure *)sc;
      float sum_sample_weight = 0.0f;
      for (int i = 0; i < sd.num_closure; i++) {
        if (CLOSURE_IS_BSDF_OR_BSSRDF(sd.closure[i].type)) {
          sum_sample_weight += sd.closure[i].sample_weight;
        }
      }
      if (!(pc->sample_weight > 0.0f)) {
        break;
      }
      const Spectrum portal_weight = pc->weight * (sum_sample_weight / pc->sample_weight);
      throughput *= portal_weight;
      throughput_kept *= portal_weight;
      throughput_uncut *= portal_weight;
      throughput_cont *= portal_weight;

      /* Only the kinds that see the surface take the portal. Light sampling's shadow ray doesn't:
       * it is blocked here, also on its way to a shadow-linked light. */
      kinds = seen;
      if (!scattered) {
        kinds &= light.shadow_linked ? 0u : ~uint(PHOTON_KIND_SHADOW);
        if (!light.via_portal && (light.soft_falloff || light.shader_at_vertex)) {
          /* A camera path reaches the light by the ray that leaves the other portal here, toward
           * the light: a Soft Falloff light and a shader that isn't constant are evaluated from
           * here, the photon's first scattering vertex lies elsewhere (photon_light_connect()). */
          Spectrum light_eval;
          float portal_t;
          if (!photon_light_connect(kg, state, &light, sd.P, &light_eval, &portal_t)) {
            break;
          }
          power *= light_eval;
        }
        light.via_portal = true;
        record_flags |= PHOTON_FLAG_TRANSPARENT_FIRST_SEGMENT;
      }
      if (!kinds) {
        break;
      }
      record_transparent++;
      transparent_bounce++;
      if (record_transparent > max(kernel_data.integrator.transparent_max_bounce, 1)) {
        break;
      }
      if (emit->casters_selected && photon_surface_is_caster(kg, &sd)) {
        via_caster = true;
      }
#ifdef __VOLUME__
      if (use_volumes) {
        /* A portal bounce is a transmission for the surface's volume (integrate_surface()). */
        volume_stack_enter_exit<true>(kg, volume_state, &sd);
      }
#endif
      const bool moved = len_squared(sd.P - pc->P) > 1e-9f;
      ray.P = moved ? pc->P : photon_surface_ray_offset(kg, &sd, pc->P, pc->D);
      ray.D = pc->D;
      /* From another place the photon may hit the same polygon again, but not the surface it
       * comes out on: that is the portal at the other end, which the camera path hits as its
       * portal bounce and which the weight above stands for. A camera ray leaving a portal can
       * meet that surface at distance 0 (see the top). */
      ray.tmin = moved ? 1e-5f * max(1.0f, reduce_max(fabs(ray.P))) : 0.0f;
      ray.tmax = FLT_MAX;
      ray.self.object = moved ? OBJECT_NONE : sd.object;
      ray.self.prim = moved ? PRIM_NONE : sd.prim;
      continue;
    }

    BsdfEval sample_eval ccl_optional_struct_init;
    float3 wo ccl_optional_struct_init;
    float pdf = 0.0f;
    float2 sampled_roughness = make_float2(1.0f, 1.0f);
    float eta = 1.0f;
    /* With sharp lobes among the closures each closure's light is estimated once (see the top),
     * the camera side's shading skipping these lobes (PhotonSharpSet). */
    const bool split_sharp = photon_shader_has_sharp(&sd);
    PhotonSharpSet sharp_set;
    sharp_set.mask = 0;
    sharp_set.signature = 0;
    if (split_sharp) {
      sharp_set = photon_sharp_set(&sd);
    }
    const int label = photon_bsdf_sample_closure(
        kg, &sd, sc, rand_bsdf, split_sharp, &sample_eval, &wo, &pdf, &sampled_roughness, &eta);
    if (pdf == 0.0f || bsdf_eval_is_zero(&sample_eval)) {
      break;
    }
    /* Weighted as a delta: a mirror or smooth refraction, or a sharp lobe. */
    const bool sharp = split_sharp && !(label & LABEL_SINGULAR) && photon_closure_is_sharp(sc);
    const bool delta_weight = (label & LABEL_SINGULAR) || sharp;
    /* The sharp lobe's closure index, before sd is shaded again (photon_sharp_camera_weight()). */
    const int sharp_index = sharp ? int(sc - sd.closure) : -1;
#ifdef __PHOTON_CLASS_RULE__
    /* M3.11.T1: a broad vertex (KernelPhoton::caustic_direct), by what the photon sampled: a
     * diffuse closure (a subsurface one is diffuse here, photon_bssrdf_to_diffuse()) or a rough
     * reflection lobe, by the class frozen at shader evaluation, before sd is shaded again. Sharp
     * glossy, transmission at any roughness (D67 A) and transparent crossings are not broad.
     * Under CPU Path Guiding the cut's threshold is off and the frozen class unset: there the
     * class rule's own threshold, from the alphas (photon_class_reflection_is_rough(),
     * M3.11.T1F), equal to the frozen class whenever the cut's threshold is on. */
#  ifdef __PATH_GUIDING__
    const bool sampled_broad = (label & LABEL_DIFFUSE) ||
                               ((label & LABEL_REFLECT) && photon_class_reflection_is_rough(kg, sc));
#  else
    const bool sampled_broad = (label & LABEL_DIFFUSE) ||
                               ((label & LABEL_REFLECT) && photon_closure_is_rough(kg, sc));
#  endif
#endif
    if (delta_weight && !(photon_label_kind(label) & kinds) && !(sharp && !scattered)) {
      /* The camera path's ray of this delta or sharp lobe doesn't see the previous vertex. At the
       * first scattering vertex light sampling can still reach the light through a sharp lobe:
       * that is decided below. */
      break;
    }

#ifdef __VOLUME__
    if (use_volumes && (label & LABEL_TRANSMIT)) {
      /* Into or out of the surface's volume, as camera paths at every transmission
       * (integrate_surface()). sd is still shaded from the photon's side, so its backfacing
       * flag says which. */
      volume_stack_enter_exit<true>(kg, volume_state, &sd);
    }
#endif

    /* Casters: Selected. The photon leaves a caster surface by a bounce that makes caustics,
     * glossy or transmission (mirrors and smooth refraction included), or straight through a
     * transparent closure (smooth thin glass is one for photons): stores further on are caustics
     * of this surface. A diffuse bounce doesn't count. What it lights is no caustic of the caster:
     * the paper label of a ticked bottle must not bring back the caustics of an unticked mirror.
     */
    if (emit->casters_selected && !(label & LABEL_DIFFUSE) && photon_surface_is_caster(kg, &sd)) {
      via_caster = true;
    }

    /* The vertex as the photon sees it; sd is shaded again below. */
    const float3 wi = sd.wi;
    const float3 P = sd.P;
    const int object = sd.object;
    const int prim = sd.prim;
    const bool transparent = (label & LABEL_TRANSPARENT);
    const float3 D = normalize(wo);
    const float3 next_P = transparent ? P : photon_surface_ray_offset(kg, &sd, P, D);

    /* At the photon's first scattering vertex camera paths connect to the light: a Soft Falloff
     * light and a shader that isn't constant are evaluated there, and if the light's ray
     * visibility hides it from some rays, what camera paths get depends on how they connect. */
    const bool first_vertex = !scattered && !transparent;
    float light_t = 0.0f;
    if (first_vertex) {
      /* Light linking: camera paths at this vertex sample the light and hit it only if it is
       * linked to this object (light_sample(), lights_intersect_impl()). A ray that leaves the
       * scene gets the world's light from any object; for the world's background light see
       * photon_closure_sums_light_eval(). */
      if (!light.is_world && !light_link_object_match(kg, object, light.object)) {
        break;
      }
      /* Through a ray portal the light was connected where the camera's ray leaves it. */
      Spectrum light_eval;
      if (!light.via_portal && !photon_light_connect(kg, state, &light, P, &light_eval, &light_t))
      {
        break;
      }
      if (!light.via_portal && (light.soft_falloff || light.shader_at_vertex)) {
        power *= light_eval;
      }
    }
#ifdef __PHOTON_SPLIT__
    /* M3.13.T3-D review item 5: only connected lights compete for the budget. */
    photon_split_surface_sample(photon_split_path,
                                kg,
                                &sd,
                                emit,
                                &light,
                                light_index,
                                step,
                                scattered,
                                label,
                                delta_weight,
                                wo,
                                throughput,
                                num_stored);
#endif
    /* The kinds that can carry the light from here toward wi, and whether some are missing: on
     * the light segment light sampling's shadow ray counts too. A transparent crossing keeps the
     * ray's kind. */
    const uint vertex_kinds = transparent ? uint(PHOTON_KINDS_ALL) : kinds;
    const uint required_kinds = first_vertex ? PHOTON_KINDS_ALL : PHOTON_KINDS_BOUNCE;
    const bool kinds_partial = (vertex_kinds & required_kinds) != required_kinds;
    const bool light_side = first_vertex &&
                            ((light.shader_flags & PHOTON_LIGHT_EXCLUDE) || kinds_partial);

    /* The vertex's factors for the full and the kept throughput, and the share of the camera
     * path's sampling toward wi that makes a glossy or transmission ray, among the full and among
     * the kept closures (photon_camera_side_glossy_share()). */
    Spectrum weight;
    Spectrum weight_kept;
    float glossy_share = 0.0f;
    float glossy_share_kept = 0.0f;
    /* The ray along which a camera path arrives here from the sampled direction, and the camera
     * side's sums toward wi (photon_camera_side_sums()). */
    const Ray camera_ray = photon_camera_side_ray(&ray, &isect, P, D);
    PhotonClosureSums full_sums;
    full_sums.num_types = 0;
    if (delta_weight) {
      if (first_vertex && !sharp && !photon_light_reached_by_delta(&light, label)) {
        /* No camera path gets this light through the delta. */
        break;
      }
      /* A mirror or smooth refraction: a delta, which evaluation toward wi from the camera side
       * can't see; or a sharp lobe, whose evaluation float can't resolve (see the top). The
       * photon's own weight, with that closure's shading-normal correction and, if it refracts,
       * 1 / eta^2. All of it the picked closure's: a sharp lobe's, and with sharp lobes around a
       * delta's, has no multiple importance (photon_bsdf_sample_closure()); elsewhere the others'
       * share at a delta is about 1e-6. */
      const float correction = photon_shading_normal_correction(sc->N, sd.Ng, wi, D);
      weight = bsdf_eval_sum(&sample_eval) * (correction / pdf);
      if ((label & LABEL_TRANSMIT) && eta != 1.0f) {
        weight /= sqr(eta);
      }
      glossy_share = 1.0f;
      const ClosureType picked_type = sc->type;
      /* SVM's cut removes every singular closure for diffuse rays, so nothing is kept, unless the
       * ray type swaps closures, which takes a Light Path node; it removes sharp lobes as every
       * microfacet closure. OSL's cut never touches singular closures (osl_closure_skip() tests
       * the glossy label only): reflection(), refraction() and a smooth thin glass without
       * transmission stay, while the smooth microfacet closures and sharp lobes are cut as
       * glossy. reflection() is GGX with alpha 0, the type of those and of rough GGX, so the kept
       * share is that of the picked closure's own weight (photon_closure_delta_weight()): each
       * light path through the vertex is counted once, by path tracing or by photons. */
      weight_kept = zero_spectrum();
      if ((sd.shader_flag & SD_HAS_LIGHT_PATH_NODE) ||
          (kernel_data.kernel_features & KERNEL_FEATURE_OSL_SHADING))
      {
        const uint64_t full_types = photon_closure_types(&sd);
        const ShaderClosure picked = *sc;
        float full_sample_weight;
        float kept_sample_weight;
        const Spectrum full_weight = photon_closure_delta_weight(
            &sd, &picked, &full_sample_weight);
        photon_shade(kg, state, &sd, &ray, &isect, rand_wavelength, true, pixel);
        const Spectrum kept_weight = photon_closure_delta_weight(
            &sd, &picked, &kept_sample_weight);
        if (photon_kept_has_other_closures(full_types, photon_closure_types(&sd))) {
          weight_kept = weight;
        }
        else if (!is_zero(kept_weight)) {
          /* Kept follows full above the cap, as in photon_closure_sums_cap(). */
          weight_kept = (kept_sample_weight >
                         PHOTON_LIGHT_PATH_MAX_KEPT_RATIO * full_sample_weight) ?
                            weight :
                            weight * safe_divide_color(kept_weight, full_weight);
          glossy_share_kept = 1.0f;
        }
      }
      if (sharp && light_side) {
        /* A sharp lobe at the first scattering vertex, where the light's ray visibility or the
         * kinds on the light segment leave camera paths only part of the light: they reach it by
         * light sampling and by BSDF sampling, as at any rough vertex. The share is the camera
         * side's light evaluation of the lobe's closure type over its plain sum, in which D
         * cancels (up to the multiple importance weight), for the kept weight alike. If the
         * camera side sees the lobe as not sharp (M3.GF item 7, sharpback: the first vertex of a
         * hit-only emitter's photon is always here), its own value weights it, as below, times
         * that share; photon_sharp_camera_weight() leaves sd shaded from the camera side. */
        if (!(sd.shader_flag & SD_HAS_LIGHT_PATH_NODE) &&
            !(kernel_data.kernel_features & KERNEL_FEATURE_OSL_SHADING))
        {
          Spectrum camera_weight = zero_spectrum();
          bool camera_rough = false;
          if (photon_sharp_camera_weight(kg,
                                         state,
                                         &sd,
                                         &camera_ray,
                                         &isect,
                                         rand_wavelength,
                                         pixel,
                                         sharp_index,
                                         sharp_set.signature,
                                         wi,
                                         D,
                                         pdf,
                                         &camera_weight,
                                         &camera_rough))
          {
            weight = camera_weight;
            if (camera_rough) {
              weight_kept = weight;
              glossy_share = 0.0f;
            }
          }
        }
        else {
          photon_shade(kg, state, &sd, &camera_ray, &isect, rand_wavelength, false, pixel);
        }
        photon_camera_side_sums(kg,
                                &sd,
                                wi,
                                false,
                                light.shader_flags,
                                light.is_mesh,
                                vertex_kinds,
                                PHOTON_SHARP_ONLY,
                                picked_type,
                                sharp_set,
                                &full_sums);
        const float sum = average(photon_closure_sums_eval(&full_sums));
        const float share = (sum > 0.0f) ? average(photon_closure_sums_light_eval(
                                               kg, state, &sd, &full_sums, &light, wi, light_t)) /
                                               sum :
                                           0.0f;
        weight *= share;
        weight_kept *= share;
      }
      else if (sharp && !(sd.shader_flag & SD_HAS_LIGHT_PATH_NODE) &&
               !(kernel_data.kernel_features & KERNEL_FEATURE_OSL_SHADING))
      {
        /* The camera side may see this lobe as not sharp (M3.GF, sharpback): then its own value
         * weights it. A rough reflection lobe there is kept by the cut, as at a rough vertex, and
         * its bounce acts as a diffuse one. */
        Spectrum camera_weight = zero_spectrum();
        bool camera_rough = false;
        if (photon_sharp_camera_weight(kg,
                                       state,
                                       &sd,
                                       &camera_ray,
                                       &isect,
                                       rand_wavelength,
                                       pixel,
                                       sharp_index,
                                       sharp_set.signature,
                                       wi,
                                       D,
                                       pdf,
                                       &camera_weight,
                                       &camera_rough))
        {
          weight = camera_weight;
          if (camera_rough) {
            weight_kept = weight;
            glossy_share = 0.0f;
          }
        }
      }
    }
    else {
      /* Shade the vertex again as a camera path arriving from the sampled direction does, and
       * evaluate its closures toward the photon's incoming direction. The camera's measurement
       * over the photon's pdf: for a transparent closure, one over the probability of picking
       * one; otherwise |D.Ng| / (|wi.Ng| pdf), since the camera's evaluation already has the
       * cosine to each closure's own normal at wi. */
      float factor = 0.0f;
      if (transparent) {
        const float pick_pdf = photon_transparent_pick_pdf(&sd);
        factor = (pick_pdf > 0.0f) ? 1.0f / pick_pdf : 0.0f;
      }
      else {
        const float cos_wi = fabsf(dot(wi, sd.Ng));
        factor = (cos_wi > 1e-8f) ? fabsf(dot(D, sd.Ng)) / (cos_wi * pdf) : 0.0f;
      }

      photon_shade(kg, state, &sd, &camera_ray, &isect, rand_wavelength, false, pixel);
      /* Sums per closure type: with a Light Path node, so the kept weights can be capped, on the
       * light side, for the light's ray visibility, and where kinds are missing. */
      const bool per_type = light_side || kinds_partial ||
                            (sd.shader_flag & SD_HAS_LIGHT_PATH_NODE);
      const int light_shader_flags = light_side ? light.shader_flags : 0;
      const ccl_private PhotonLight *side_light = light_side ? &light : nullptr;
      const PhotonSharpFilter filter = split_sharp ? PHOTON_SHARP_SKIP : PHOTON_SHARP_ALL;
      if (per_type) {
        photon_camera_side_sums(kg,
                                &sd,
                                wi,
                                transparent,
                                light_shader_flags,
                                light_side && light.is_mesh,
                                vertex_kinds,
                                filter,
                                CLOSURE_NONE_ID,
                                sharp_set,
                                &full_sums);
        weight = photon_closure_sums_total(kg, state, &sd, &full_sums, side_light, wi, light_t) *
                 factor;
      }
      else {
        weight = photon_camera_side_eval(kg, &sd, wi, transparent, split_sharp, sharp_set) *
                 factor;
      }
      if (!transparent && emit->cut_keeps_glossy) {
        glossy_share = photon_camera_side_glossy_share(kg, &sd, wi);
      }

      if (transparent && !scattered) {
        /* Before the first scattering bounce the kept throughput follows the full one: shadow
         * rays are never cut, so light sampling at the first scattering vertex crosses with the
         * full weight, and so does a BSDF-sampled diffuse ray from there, since the cut leaves
         * transparent closures as they are (smooth thin glass too, with its coat's attenuation,
         * see the top). Not so under a cut OSL layer or with a Light Path node: there light
         * sampling and a diffuse ray cross with different weights, and photons take the
         * former's. */
        weight_kept = weight;
      }
      else if (!photon_cut_can_change(&sd) ||
               (kernel_data.integrator.photon_rough_threshold > 0.0f &&
                photon_cut_keeps_rough(kg, &sd)))
      {
        weight_kept = weight;
      }
      else {
        const uint64_t full_types = photon_closure_types(&sd);
        photon_shade(kg, state, &sd, &camera_ray, &isect, rand_wavelength, true, pixel);
        if (photon_kept_has_other_closures(full_types, photon_closure_types(&sd))) {
          weight_kept = weight;
        }
        else if (per_type) {
          PhotonClosureSums kept_sums;
          photon_camera_side_sums(kg,
                                  &sd,
                                  wi,
                                  transparent,
                                  light_shader_flags,
                                  light_side && light.is_mesh,
                                  vertex_kinds,
                                  filter,
                                  CLOSURE_NONE_ID,
                                  sharp_set,
                                  &kept_sums);
          if (sd.shader_flag & SD_HAS_LIGHT_PATH_NODE) {
            photon_closure_sums_cap(&kept_sums, &full_sums);
          }
          weight_kept = photon_closure_sums_total(
                            kg, state, &sd, &kept_sums, side_light, wi, light_t) *
                        factor;
        }
        else {
          weight_kept = photon_camera_side_eval(
                            kg, &sd, wi, transparent, split_sharp, sharp_set) *
                        factor;
        }
        if (!transparent && emit->cut_keeps_glossy &&
            !photon_kept_has_other_closures(full_types, photon_closure_types(&sd)))
        {
          glossy_share_kept = photon_camera_side_glossy_share(kg, &sd, wi);
        }
      }
    }

    /* A camera path that arrives here from the sampled direction goes on toward wi by a diffuse
     * ray, with the cut at the previous vertex (the kept throughput so far), or by a glossy or
     * transmission ray, without it (the uncut one). A transparent crossing keeps its ray. */
#ifdef __PHOTON_SPLIT__
    photon_split_weight(photon_split_path, weight, throughput * power);
    /* M3.13.T3-D review item 2: both sides of this vertex use the same shading
     * seed and wavelength. Only the continuation takes the child's stream. */
    if (switch_stream) {
      photon_index = photon_split_child_index(photon_split_path->ordinal,
                                              photon_split_path->child);
      if (!spectral) {
        rand_wavelength = photon_rng_1D(emit, photon_index, PHOTON_RNG_WAVELENGTH);
      }
      INTEGRATOR_STATE_WRITE(state, path, rng_pixel) = hash_uint2(photon_index, emit->seed);
#  ifdef __VOLUME__
      if (use_volumes) {
        INTEGRATOR_STATE_WRITE(volume_state, shadow_path, rng_pixel) = hash_uint2(photon_index,
                                                                                  emit->seed);
      }
#  endif
    }
#endif
    const Spectrum uncut_before = throughput_uncut;
    if (transparent) {
      throughput_uncut *= weight;
    }
    else {
      throughput_uncut = weight *
                         (throughput_kept * (1.0f - glossy_share) + uncut_before * glossy_share);
    }
    /* A camera path that leaves the next store by a rough lobe arrives here with the cut: across a
     * transparent crossing it keeps what it had, at a scattering vertex it finds the full light
     * through the kept closures (throughput_cont). */
    if (transparent) {
      throughput_cont *= weight_kept;
    }
    else {
      throughput_cont = weight_kept * throughput;
    }
    throughput *= weight;
    if (glossy_share_kept > 0.0f) {
      /* The cut left a closure that isn't sampled as diffuse (see throughput_uncut). */
      throughput_kept = weight_kept * (throughput_kept * (1.0f - glossy_share_kept) +
                                       uncut_before * glossy_share_kept);
    }
    else {
      throughput_kept *= weight_kept;
    }
    if (is_zero(throughput) && is_zero(throughput_kept)) {
      /* Nothing left to store. Stop here instead of following the photon through every
       * transparent surface up to the bounce limit (e.g. alpha cards). */
      break;
    }

    if (transparent) {
      /* Straight through, like camera paths: not a bounce. Only the kinds that see the surface
       * cross it this way. */
      kinds = seen;
      if (!scattered && !(sd.shader_flag & SD_HAS_TRANSPARENT_SHADOW)) {
        /* Transparent Shadows off on the material: a shadow ray is blocked here (the shadow
         * filter in bvh/intersect_filter.h), so light sampling at the first scattering vertex
         * gets nothing through this surface. BSDF-sampled rays still cross it, except toward a
         * shadow-linked light, which they reach only by a dedicated shadow ray. */
        kinds &= light.shadow_linked ? 0u : ~uint(PHOTON_KIND_SHADOW);
      }
      if (!kinds) {
        break;
      }
      record_transparent++;
      if (!scattered) {
        record_flags |= PHOTON_FLAG_TRANSPARENT_FIRST_SEGMENT;
      }
      transparent_bounce++;
      /* No camera path passes more (photon_path_transparent_allows()). */
      if (record_transparent > max(kernel_data.integrator.transparent_max_bounce, 1)) {
        break;
      }
      ray.P = P;
      ray.self.object = object;
      ray.self.prim = prim;
      continue;
    }
    scattered = true;
#ifdef __PHOTON_CLASS_RULE__
    /* M3.11.T1: the stores from here on aren't direct after a broad vertex; under the test rule
     * (CYCLES_PHOTON_DIRECT_RULE=kept, the design's alternative) after any vertex whose kept
     * weight isn't 0. */
    if ((kernel_data.integrator.photon_class_debug & PHOTON_CLASS_DEBUG_KEPT_RULE) ?
            !is_zero(weight_kept) :
            sampled_broad)
    {
      caustic_direct = false;
    }
#endif

    /* The next segment is carried by the camera rays that see this surface. */
    kinds = photon_bounce_kinds_seeing(kg, object);
    if (!kinds) {
      break;
    }

    /* A camera path makes the photon's bounces in reverse and connects to the light at the
     * photon's first scattering vertex: that bounce isn't on its way there. */
    if (first_vertex) {
      if (label & LABEL_SINGULAR) {
        record_flags |= PHOTON_FLAG_SINGULAR_FIRST;
      }
    }
    else if (label & LABEL_REFLECT) {
      if (label & LABEL_DIFFUSE) {
        record_diffuse++;
      }
      else {
        record_glossy++;
      }
    }
    else {
      record_transmission++;
    }

    /* The photon's own counts, for shading (the Light Path node's depth outputs). */
    bounce++;
    if (label & LABEL_REFLECT) {
      if (label & LABEL_DIFFUSE) {
        diffuse_bounce++;
      }
      else {
        glossy_bounce++;
      }
    }
    else {
      transmission_bounce++;
    }

    /* Bounce limits: stop once even a camera path that sees the next surface directly couldn't use
     * the photons from there on (photon_gather_bounces_allow()). */
    if (!photon_trace_bounces_allow<extended>(kg,
                                              &light,
                                              record_diffuse,
                                              record_glossy,
                                              record_transmission,
                                              record_volume,
                                              record_flags) ||
        !photon_russian_roulette(kg,
                                 emit,
                                 photon_index,
                                 step,
                                 bounce,
                                 emit->roulette_ref,
                                 &throughput,
                                 &throughput_kept,
                                 &throughput_uncut,
                                 &throughput_cont))
    {
      break;
    }

    ray.P = next_P;
    ray.D = D;
    ray.tmin = 0.0f;
    ray.tmax = FLT_MAX;
    ray.self.object = object;
    ray.self.prim = prim;
  }

  return num_stored;
}

CCL_NAMESPACE_END
