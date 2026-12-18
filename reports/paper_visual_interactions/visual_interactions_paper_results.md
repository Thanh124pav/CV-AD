# Expanded visual-feature interaction study

Complete:300 fresh scenes/100logs;90train/60validation/150officialtest scenes. Primary gain supported=True.

This document reports all planned methods, including null/negative results. Original26-scene pilots are excluded from the new study. Source checkpoint training provenance still requires verification before claiming source-model training disjointness.

## Locked primary test

Method | quality % | regret ×100 | zero %
---|---:|---:|---:
adaptive | 57.259 | 9.675 | 6.00
fixed | 54.752 | 9.871 | 6.00
mean_ensemble | 54.375 | 9.942 | 6.00
original | 55.191 | 9.822 | 6.00
random_mask_ensemble | 55.177 | 9.835 | 6.00
random_profile | 55.592 | 10.499 | 6.67

![Primary results](../../runs/cv_deep_20261209/paper_visual_interactions_20261211/figures/primary.png)

Gain gate is intersection of practical quality delta>=0.5pp, positive95%CI, regret/native/zero noninferiority bounds. Exact contrasts in PRIMARY_RESULTS.json. A gain in one secondary method does not replace the adaptive primary.

## Interaction order and positional coverage

![Exact functional ANOVA](../../runs/cv_deep_20261209/paper_visual_interactions_20261211/figures/interaction_orders.png)

Each scene has1008global56pxwindows atblur/sharpen±0.5.48frozen scenes additionally full28pxgrid and3125joint5-level profiles;6havefull14pxgrid. 355common profiles coverall243ternary configurations plus125orthogonal5-level rows ofstrength3. FunctionalANOVA is uniform over the artificial intervention grid; not a natural-image distribution or semantic causal claim.

FACTORIAL_RESULTS.json andanova.csv showvariancebyinteractionorder,oracle-assistedoptimisticceilings,andcoveragecounts. Full3125results were not used to pick a test-time configuration from test labels.

## Visual mechanisms and controls

VISUAL_MECHANISMS.json retains isolated top5 effect correlations, conditional blur-to-sharp sign reversals across625contexts/feature, full-grid concentration and spatial coordinates. cv_structure_controls.csv reports equal-pixel/equal-RMS Sobel high/low/random controls plus mean-preserving and bilateral blur. These quantify how ranking responds; they do not establish improved accuracy or semantic causality.

## Downstream and cross-scorer
{
  "adaptive": {
    "pdms": {
      "delta": 0.0022093478312132375,
      "ci95": [
        0.0007731317525942694,
        0.0038907566966357764
      ],
      "logs": 24,
      "scenes": 24
    },
    "zero": {
      "delta": 0.0,
      "ci95": [
        0.0,
        0.0
      ],
      "logs": 24,
      "scenes": 24
    }
  },
  "random_profile": {
    "pdms": {
      "delta": -0.029117431295128147,
      "ci95": [
        -0.08551546899904197,
        0.0010648184878009445
      ],
      "logs": 24,
      "scenes": 24
    },
    "zero": {
      "delta": 0.02777777777777778,
      "ci95": [
        0.0,
        0.08333333333333333
      ],
      "logs": 24,
      "scenes": 24
    }
  }
}
{
  "quality": {
    "delta": 0.001993810613051564,
    "ci95": [
      -0.005264750719593211,
      0.01019232154676654
    ],
    "logs": 22,
    "scenes": 22
  },
  "native": {
    "delta": -0.00019094455961318,
    "ci95": [
      -0.012392795420199585,
      0.010391160591750815
    ],
    "logs": 22,
    "scenes": 22
  },
  "ooc": {
    "delta": 0.0033115009142592323,
    "ci95": [
      -0.0024471251252528104,
      0.010286414224367615
    ],
    "logs": 23,
    "scenes": 23
  },
  "regret": {
    "delta": -0.005056480094649281,
    "ci95": [
      -0.01659360841460164,
      0.0011848219285039985
    ],
    "logs": 24,
    "scenes": 24
  },
  "pdms": {
    "delta": 0.005056480094649281,
    "ci95": [
      -0.0011848219285039985,
      0.01659360841460164
    ],
    "logs": 24,
    "scenes": 24
  },
  "zero": {
    "delta": 0.0,
    "ci95": [
      0.0,
      0.0
    ],
    "logs": 24,
    "scenes": 24
  }
}

CEMuses3pairedseeds on24fixedtestscenes andper-native score-scale matching to controlcomfortpenalty. Rawofficialsingle-stagePDMS,notEPDMSorclosed-loop. GTRStransferssameimageintervention oncommonDrivoR-originbank; doesnotestablishallscorersorown-nativeOOCgeneralization.

## Reproducibility and limits

PRECOMMIT.json,manifest/model/code hashes andTEST_OUTCOME_OPENING.json document separation. Exact sample/missingstrata andcitysubgroups included; subgroups andoracleceilingsareexploratory. Fullscores,logits,profileindices andGT are retained. Adaptiveinference includesfull localizationand355queries; reportcompute instead ofclaimingrealtime. No omittedfailedscene orpost-test re-selection.
