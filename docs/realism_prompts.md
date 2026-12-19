# PhotoMaker + Juggernaut XL — less plastic, more real

Current baseline (from the package): 832×1216, 30 steps, CFG 6.0, seed 42,
EulerDiscreteScheduler, start_merge_step = 10.
Current local prompt leans "beauty render": *elegant, bright modern studio,
photorealistic, ultra detailed, soft daylight* — those words push airbrushed skin.

## Rules that matter more than adding "photorealistic"
1. Shoot closer. Full-body at 832×1216 leaves too few pixels for the face, so
   skin gets smoothed. Waist-up / three-quarter gives pores and hair detail.
2. Describe a real camera situation, not a render: one window, overcast light,
   mixed colour temperature, imperfect background, fabric wrinkles, flyaway hair.
3. Ask for imperfections: visible pores, fine lines, slight facial asymmetry,
   minimal makeup, natural teeth, catchlights in the eyes.
4. Avoid: flawless, perfect, ultra detailed, masterpiece, 8k, elegant studio,
   beauty lighting, soft daylight (on its own). They trigger glamour retouching.
5. Keep the PhotoMaker trigger: `woman img`.

## Variant 1 — natural window portrait (start here)
```
a woman img, waist-up candid portrait in a modest long dress, standing beside a real apartment window, overcast daylight from one side, soft shadows on one cheek, visible skin pores and fine lines, minimal makeup, slight facial asymmetry, flyaway hairs, natural relaxed expression, fabric wrinkles, ordinary room background slightly out of focus, shot on 85mm lens at f/2.8, ISO 400, subtle film grain, true-to-life colour
```

## Variant 2 — documentary / phone-photo realism
```
a woman img, three-quarter length snapshot in everyday clothes and flat shoes, standing on a Hong Kong street in late afternoon, mixed daylight and shop-light colour, candid unposed moment, looking slightly past the camera, natural skin texture with pores and shine on the forehead, stray hairs, creased clothing, real street clutter in the background, slight motion softness, smartphone photo, mild noise, no retouching
```

## Variant 3 — editorial but real skin
```
a woman img, waist-up editorial portrait in a modest tailored outfit, plain textured wall, single large softbox from the left with visible falloff, catchlights in the eyes, detailed iris, visible pores, fine lines around the eyes, natural lip texture, individual hair strands, matte skin with a little natural shine, muted colour grade, shot on medium format, shallow depth of field
```

## Negative prompt (add to the existing one)
```
plastic skin, airbrushed, beauty filter, glamour retouching, CGI, 3d render, doll, wax figure, mannequin, overly smooth skin, flawless skin, perfect symmetry, porcelain skin, oversaturated, HDR, studio beauty lighting, cartoon, illustration, deformed hands, extra fingers, missing fingers, blurry, low quality
```
Keep your existing clothing/coverage negatives in front of this if you want them.

## Settings test grid (same seed, change one thing at a time)
| Test | Size | Steps | CFG | start_merge_step | What it tests |
|---|---|---|---|---|---|
| A baseline | 832×1216 | 30 | 6.0 | 10 | current output |
| B closer + prompt 1 | 832×1024 | 35 | 5.0 | 10 | face pixels + lower CFG |
| C sampler | 832×1024 | 35 | 5.0 | 10 | DPM++ 2M Karras instead of Euler |
| D identity merge | 832×1024 | 35 | 5.0 | 14 | later ID merge = more base-model texture, slightly weaker likeness |

Notes:
- Lower CFG (4.5–5.5) usually looks less "cooked" than 6+ on Juggernaut XL.
- If likeness drops too much at start_merge_step 14, go back to 10–12; if the
  face looks pasted/smoothed, later merge helps.
- Reference photos: 4–6 clear, unfiltered, varied light/expression. Beauty-
  filtered references teach the model plastic skin.
- Post: a little grain and a slight downscale read as "photo". Avoid strong
  face-restore (GFPGAN/CodeFormer at high strength) — it re-plasticises skin.
  If upscaling, use low denoise (about 0.25–0.35) img2img.
- Bigger change if still plastic: try a more photographic SDXL base
  (e.g. RealVisXL / epiCRealism XL class models) with the same PhotoMaker
  adapter, keeping prompt and seed fixed for a fair comparison.
