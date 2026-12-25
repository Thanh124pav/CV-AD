# Outcome-blind protocol for paper experiments

Pilot results motivated these hypotheses; this is a local versioned protocol lock before new test outcome access, not an external preregistration.

Dataset:100 fresh logs,300 scenes.30navtrain logs forfit,20forvalidation,50officialnavtest logs forfinalconfirmation.3scenes/log, all100excluded from previous intervention studies.4maplocations selected where available; exactdistribution inmanifest.

Coverage:full56px grid1008windows per scene, bothblur/sharpen. Full28px grid on48preselected scenes; full14px grid on6. Primarytop5chosenbydirectimageintervention, disjointwindows. Multiscale controls14/28/56.

Combinations:all243ternary5-feature profiles plus125GF5orthogonal profiles (strength3),355unique profiles onallscenes; all3125five-level profiles on48preselected scenes. Random-location profiles asbudget-matched control.

Primarygainclaim:scene-conditional selector trained ontrain only,hyperparameters andthreshold selected onvalidation. Frozen150officialtestpredictions beforetestoracles. Gain requirespositiveCI andpracticalaccuracygain, plusnative/regret/zero guards. Exactendpoints/thresholdsinPRECOMMIT.json.

Mechanismclaims:interaction-orderANOVA,within-sceneeffectcorrelation,effectdimensions,scale/localizationcoverage. Theseareseparatefrompolicygain. Oracle-bestprofilesareoptimisticdescriptiveupperbounds,neverarealizablepolicy.

Secondary:unchangedCEMwith3seeds on24preselectedtestscenes; GTRS-Augtransfer onthe same subset. FullrankingstudyusesoriginalfrozenDrivoR. Rawofficialsingle-stagePDMS,notEPDMSorclosed-loop.

Checkpointtrainingprovenance mustbeverified separately beforeclaimingmodel-trainingdisjointness. Officialnavtest assignment alone doesnotprovethis foranarbitrarydownloadedcheckpoint.

Allcode/config/model/data hashes,failures,andresumedjobstatesare retained. Donotsilentlyreplacefailedscenes,reselectaftertest,orreportpilot-onlygainasconfirmation.
