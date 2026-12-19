## CS 670 - Visibility-Aware Multi-Stream ST-GCNs for Robust Cross-Domain Action Recognition

**Members**: Ali Rizvi and Rishab Pangal

Skeleton-based action recognition models usually assume complete skeletons, yet real skeletons often have hidden, out-of-frame, or misplaced joints. Missing joints are typically stored as $(0,0)$, which turns into large, fake jumps in the bone and motion streams that make multi-stream ST-GCNs accurate. We propose a visibility-aware three-stream ST-GCN that carries each joint's visibility flag through the joint, bone, and motion streams and into masked spatial and temporal attention, combined with learned stream fusion and a shared 13-joint graph for transfer from NTU RGB+D to Penn Action. Because clean Penn Action accuracy saturates near 99\%, we evaluate where the task is hard, using seeded occlusion, limb dropout, and jitter on Penn Action and on NTU RGB+D, an interpolation baseline, and test clips grouped by naturally missing joints. Gating improves accuracy under 80\% occlusion by 5.97 points on Penn Action and 9.20 points on NTU RGB+D, where it also improves clean accuracy by 2.30 points ($p<10^{-5}$). Gating does not protect against coordinate noise, which temporal smoothing largely recovers.

This project uses the open-source implementation of ST-GCN provided by [MMAction2](https://github.com/open-mmlab/mmaction2).
