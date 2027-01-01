#!/usr/bin/env python3
"""Verify Q8 logs offline or run one explicitly authorized RAM-only SC64 transition.

Only the assigned operator may use capture/restore. They are separate operations.
Each ends where it finishes, including on timeout or failure. No implicit park.
"""
from __future__ import annotations

import argparse
from collections import deque
import contextlib
import datetime as dt
import json
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import q8_capture_log as logs  # noqa: E402

# These are complete, big-endian ROMs. Never stamp, patch, or accept a
# command-line address, arbitrary payload, or unrecognized starting image.
IMAGES = {
    "tinybrain-sd-fresh": (311296, "60c92339d464caaf60211eaf229dc58cae1bedf18a8bf3246e1180323c20a4b3"),
    "tinybrain-sd-lean": (311296, "689bc3978ad6a2ae797b2ba24a698e38cce59cf0fbbf3bdd8d552c809507e283"),
    "tinybrain-sd-bands": (311296, "f2449e65c5dab1e4e638f03bd19915a0a5fdc967b9454dff020933aa30fa7f11"),
    "tinybrain-sd-gap": (311296, "7a92b3f9790e14f72f9569e2060bb14e789a4e3fc37e5362199b9937c80f8b6a"),
    "tinybrain-sd-edges": (311296, "8a57a2c2ba337d3238d789570add050f479369cc55f4b5c58eb0174a6ebb6926"),
    "tinybrain-sd-sizes": (311296, "607cba1e11424e52f6a6f084a43c3242dfbe6b777bcf66ab207f16bd4b453270"),
    "tinybrain-sd-concurrent": (294912, "d68487b5976d2f29215d7fa60adfdeec6759cec1676da822c8f6ccd9057792a2"),
    "tinybrain-q4-issue": (294912, "8275b5a4c477400b157dea31726e1f92c5566fadf32cad413cac128e841bae3d"),
    "tinybrain-joint-whole-v6-lookahead": (737280, "1453bdca92785bbeabbcf834b4bcd3659551737d769d2e21b7c7f66819be33cb"),
    "tinybrain-joint-whole-v6-qi": (737280, "021d64243db437e1750df9f906bc6c27c8121139664a8372709038c094fc63ea"),
    "tinybrain-joint-whole-v6-sd": (737280, "d769498105fce7fb7e1ade12ddc72a62dda7afc75f694088b68d5d071238fc9a"),
    "tinybrain-joint-whole-v6-both": (737280, "9c41b9073ac2ce82e16a4ee58ae33d5d88cd840b7b2227405688a360f73b695d"),
    "tinybrain-joint-whole-v6-cost": (737280, "0be3c4a9aca80aafc62232d93ce556291a36e9001577d6e398d2aa4fe5b33f3e"),
    "tinybrain-joint-whole-v6-controller-cost": (737280, "59686a506880819409e0600d6b2eaa58bdfd9c5b0ffddc03fbb54120395d5e62"),
    "tinybrain-joint-whole-v6-controller-pair": (737280, logs.JOINT_WHOLE_V6_CONTROLLER_PAIR_ROM),
    "tinybrain-joint-whole-v6-phase800": (737280, "208f18a6e8495f72a6c9594c28050d44b83d9818d8b197be3c849d37d58ac0ce"),
    "tinybrain-joint-whole-v6-sdwait": (737280, "1d2935badfcfa6defec6f54cd22927e5757c25b20e1d315f0d53accb62f18f41"),
    "tinybrain-joint-whole-v6-q6equal": (737280, "c5620d34cbdf4f17d09dafe398f6d2424c76582f9f5071cd054b69a2a24b9a52"),
    "tinybrain-joint-whole-v6-imem-dma": (737280, "0fcc7388b36f416b7852266e76463222e45ad9639c40e51e415aa80a8b5fd288"),
    "tinybrain-joint-whole-v6-imem-pair": (737280, "b6a12cfefcd7b06858c03dd99a0aae0cad51dec58c21c13f0fe6123df262fe25"),
    "tinybrain-joint-whole-v6-full-pair": (737280, "25117188243f2946a1227b826c2887ae4eb9ec483c25b12b649cd9ec67a4f01d"),
    "tinybrain-joint-whole-v6-token-control": (737280, "a2948418beebaffc2e9f8fb928139bd453f348b6bda9c5e8b8ab30b341fb4a52"),
    "tinybrain-joint-whole-v6-token-rebind": (737280, "dddedd5a998f28b71ac6a0ff8b510c026f25590c9ab8bacc5f60e2441e03d308"),
    "tinybrain-joint-whole-v6-token-matrixctl": (737280, "91a92081d8dd7cc1fead294131590030ef2897d74c6c1c92b59c4d6fde372cf6"),
    "tinybrain-joint-whole-v6-token-matrix": (737280, "243a25fbd79c72764ebb6c06e091434adb4fe3c8a4c0f4c27cb23e5232b71fe0"),
    "tinybrain-joint-whole-v6-token-voctl": (753664, "0caa92385d47b2deebbdd41e90a294e1722668216905d16669eab677c8b6d652"),
    "tinybrain-joint-whole-v6-token-vo": (753664, "178551ede3a82498e5b41db61144f82b30ad1a5cbafad4d3a770f21369d9230d"),
    "tinybrain-joint-whole-v6-token-bankctl": (753664, "c4e0bbef14fc575eeec403da10749537492fdfa8c958ad1a5a047c29d14edd58"),
    "tinybrain-joint-whole-v6-token-bank": (753664, "caead4a581541464944e8706ae479487e5515244fe8370bd818ec4066d690380"),
    "tinybrain-joint-whole-v6-token-fourctl": (753664, "dba1179e6d9d6263b706bc06ff187f72a7aa45345a1bcbf242963705946aed2e"),
    "tinybrain-joint-whole-v6-token-four": (753664, "f12434d246154f128848fb312aa44237c61047c05e89f6874c14f11a956bb39f"),
    "tinybrain-joint-whole-v6-token-vo-b10": (753664, "738fe3ee97bb44dbee74462a5175639504b16a13725923adfe83ac42254505f8"),
    "tinybrain-joint-whole-v6-token-vo-b10-off": (753664, "9c6a9c32e20afb9049c075fa3f05de594f8e1ad5006c53b4d731c61bd6718ebd"),
    "tinybrain-joint-whole-v6-token-vo-off": (753664, "c9d0674e1b3dae0124ae38206a1739cddc8f13d96059e9c6df6bef8e302cf37c"),
    "tinybrain-joint-whole-v6-token-sdctl": (737280, "b970218e1254c4303248e5c0569c35dd65b2cd45ea29badda77d426d62e0c133"),
    "tinybrain-joint-whole-v6-token-sdplan": (737280, "729ab280e69ebd6f55c76927b3b80821dada9a5aa31e5d9e15ea565a23a7a654"),
    "tinybrain-joint-whole-v6-token-partial": (753664, "f49ba3adbb698f4332d63315ef2c4305001a4173bf94d9d1b881b89cb834d723"),
    "tinybrain-joint-whole-v6-token-costctl": (753664, "110256e3426ed69dc71e4aef19378fa3069bc893f8a875fb3ffe41ecf73d2ecc"),
    "tinybrain-joint-whole-v6-token-costpartial": (753664, "21298bbeefde1df07b45531df46a666107045ac9f8f21409543912ea60119368"),
    "tinybrain-joint-whole-v6-q4w": (753664, "d49d087047f34f49a2c9433adbf46979e14648ae0ec43406518d90d95876ce87"),
    "tinybrain-joint-whole-v6-qi-pair": (737280, "afa169bc4af7bef2bc7576eb5404a6e661ea5674b496e40d1690022f8ce2f2da"),
    "tinybrain-joint-whole-v6-events": (753664, "8594c2961a9dfb0d36a2b7756ba6ebf4dcc49bbd7d67a63232e8ebedff99a279"),
    "tinybrain-joint-whole-v6-events-wide": (753664, "fe76a4f1fda62d92f74e544ba8ea1f36f5babed7a19fcc574b62609d24ce1c7f"),
    "tinybrain-joint-whole-v6-q6d": (753664, "bdcd17aae48d5f52bd6741b230ee817fe2593f05808862cce3694d857421c42c"),
    "tinybrain-joint-whole-v6-q6d-control": (753664, "ee33c61efd3b86afbbb83739b9f522eb45a85eed444eca445b98fd55e8bb2eaf"),
    "tinybrain-joint-whole-v6-q6d-events": (753664, "c7ad9665e11490fc5bf008244fc4ce2060a9c4c4dff6476be83f8f47a8fd810c"),
    "tinybrain-joint-whole-v6-q6d-control-events": (753664, "414037d5aaa88516c3240a222dce57abe023e62960e8dd405d0e6375afdb482f"),
    "tinybrain-joint-whole-v6-queue4": (753664, "f32b910171d7de079b46256bdb704d49583a438bf644393b397c9c1ad9227156"),
    "tinybrain-joint-whole-v6-queue8": (753664, "d5830c634a19fe709df6abdf58ae742ce82755c6d9dd705ed6def2b98b13e572"),
    "tinybrain-joint-whole-v6-queuepair4": (753664, "d47c8751e0950e05d463e3a6ae9aee4509f5bc6ac186f1de2d918cb63f16105c"),
    "tinybrain-joint-whole-v6-queuepair8": (753664, "01148015adeecfd2ad2c213b5243af793990b3488cb84819a933458a264cc1ac"),
    "tinybrain-joint-whole-v6-q6dqueue4": (770048, "18a7f7e0722af2380aebfa0364b95d8b61cc1f2712d0bd5cdb5c293115e3ad9c"),
    "tinybrain-joint-whole-v6-q6dqueue8": (770048, "e0cac499b3a20f593a5e4298fd4549d1558e3b9e3f16f8164647db92af38d6ea"),
    "tinybrain-joint-whole-v6-b10-retain32": (737280, "f589fb4dc51b0861dacc2d5989c55a440d57e7e1ec1e3fabd660df6fe3acfeb4"),
    "tinybrain-joint-whole-v6-b10-retain48": (753664, "da60fb831ffd5c2bc1dcdd7905a0ffc38ba3dde92daaf42369bd9aa645187671"),
    "tinybrain-joint-whole-v6-b10-common32": (753664, "8f625ad3ba03710906ece0db46bff253f60e93a2aa2029714e9d3c926118d6aa"),
    "tinybrain-joint-whole-v6-b10-common48": (753664, "7830b11b2d138300b5ee8cf19fbb7e0564a5dc003d5de716951924cbd641d2db"),
    "tinybrain-joint-whole-v6-q6dt4-base": (753664, "180f9664a56a82d0e24dba9fdb3224c3fcafe9d4832eda07889bd344553d007a"),
    "tinybrain-joint-whole-v6-q6dt4-attn": (753664, "4d7d0689553673b850c6cd7c368efc30eb2094be6bdbad98fbe47f8184c8a80a"),
    "tinybrain-joint-whole-v6-q6dt4-expert": (753664, "31c15116a78444d5ee80f725e2f6aa55f035e14b8327342ab79195083164f17d"),
    "tinybrain-joint-whole-v6-q6dt4-both": (753664, "7ab49af2a0c98585c286287870af265aefde63e8abbd3e65ab515c3c5a5c3355"),
    "tinybrain-joint-whole-v6-q6dv-a": (753664, "856ffdce57498ee3e8c3b3a1942c6cccafdfabfc6aef575dca3f686447a0aa06"),
    "tinybrain-joint-whole-v6-q6dv-b": (753664, "db05001d55d0173ddba312793d0e491acd0463404851540579b35ae9a54e6630"),
    "tinybrain-joint-whole-v6-q6dv-c": (753664, "227378f9823658b93b12f98c4e3583e4d067b66acdac84749c25be80387504b0"),
    "tinybrain-joint-whole-v6-q6dvc-base": (753664, "6dea44bb0accfc3eff65a16d06e47d33c0045faba42b687a18112e533876f5f5"),
    "tinybrain-joint-whole-v6-q6dvc-both": (753664, "5c42518f8ef827571cd18837cde314bbe4b8519b6099f8a0de1e652e9bcb14af"),
    "tinybrain-joint-whole-v6-choosev-full": (753664, "0204f2219f44c238b254729aa8bd1ef69cb6b4330b619501535b4654695356f7"),
    "tinybrain-joint-whole-v6-choosev-limited": (753664, "90ecec3135044509a506690b113730f7f452b095bafd98d51f37d472c8d1d081"),
    "tinybrain-joint-whole-v6-choosev-arenaf": (753664, "e59c858841dfe06d7f7644e3d2d1e57a180f2506311c9f487b85a1d8d5d966bd"),
    "tinybrain-joint-whole-v6-choosev-arenap": (753664, "e96cf35620bbeae2cc032094fda0126bf939e9ce1176484c641d214977941213"),
    "tinybrain-joint-whole-v6-b18-common32": (753664, "501f8b55d586955efaf5cc6a933c392c11ea642d35a7f596f765511a9998f872"),
    "tinybrain-joint-whole-v6-b18-common48": (753664, "c82477f51422e9816547f9ddda456c51d37e601d5dbd834609ad40199202fe04"),
    "tinybrain-joint-whole-v6-q6dt5x8": (753664, "2f5104375456db7bb72d0f95023398fa4221dc1011e19f0356c194dacbcd9b1b"),
    "tinybrain-joint-whole-v6-q6dt5x16": (753664, "6715a88b830cb4fe2e7e4dddbe82f4a7e72f7342fc17526e3e0d726b3ffb5f9f"),
    "tinybrain-joint-whole-v6-q6dshift0": (753664, "a20accb81f554b652fe7d842eadd794d716882445b4140f28523001c16b04c48"),
    "tinybrain-joint-whole-v6-q6dshift128": (753664, "559bc8217a9cc72401f316717143e7a94d82cd30548d2011c8bfc2d3c47b7334"),
    "tinybrain-router-choice-b10-cpu": (753664, "f8f0561be9e3f18870ad1cff1543c91d93cdd3f16bc63926cb64b0eb7e315da0"),
    "tinybrain-router-choice-b10-selected": (753664, "56526b6ac9a472d501880810412ac727993bc5712d76c98ef4a5298469ae30e8"),
    "tinybrain-q6d-apcpu": (753664, "de6c3b798b80f331b63f2b54dad50aaabfbc066c8606e267d702c37c073cb8c5"),
    "tinybrain-q6d-aprsp": (753664, "e3cafbfd6f55ca38295136c58e7d00922b804eec51d6014247faea71864fc695"),
    "tinybrain-router-choice-fold-cpu": (770048, "18606ea9903e3e9d2c1eb0166e49e44b674ef4ccb50f1941f6bb557e10f2fd67"),
    "tinybrain-router-choice-fold-selected": (770048, "0b456612e596fd417776599d2afa6ff5f2bdd4459274882cffbc6ca46199a338"),
    "tinybrain-router-prep-profile": (786432, "ee8c22fb14c9cf1bc2d42093ede3b34254baea9852dc392e8ed783ce9b9c15ed"),
    "tinybrain-router-prep-make": (770048, "4afc7fdb76ba2ef0d6039dfb5010569ff470755b8e4619f195f423d9b28dd655"),
    "tinybrain-router-prep-dual": (770048, "9550be77891d881341d204447d0979f861d66d3cf3a648255621dcac0aec7cf5"),
    "tinybrain-router-prep-attn6": (786432, "73b6d57d2afeecb42c7245daede589819753f4651b1dc2d270eda2273203a28c"),
    "tinybrain-router-prep-pack6": (786432, "5629963efded68f630a0ab271b67f486c2d17068cb5f1f072bcebe31e9aee904"),
    "tinybrain-sw-placement-conflict2": (770048, "aa940750c7dca5653d1db967852ba572c4a1f42785e4c259fea4f780fe7cf238"),
    "tinybrain-sw-placement-clear2": (770048, "fa7d6fbe8eea177487f441ce77d0627e2d633d16d2eef77f5468033bfea79d83"),
    "tinybrain-router-prep-copy": (786432, "c0d0ea30b2a9cc92d836026d082c38d9055047f587604dd9cbb23e60f1c67d37"),
    "tinybrain-router-prep-view": (786432, "a3808fdebd1d08c6b6495eeed5d0d6728a18d989a074c09fca105d2790dd8588"),
    "tinybrain-router-prep-view-dual": (786432, "2b0f6a3a0293c517672f9046fb35734bf744267ad995f9f97a445599d5c8293b"),
    "tinybrain-router-ordinary-view": (786432, "33eb20014378f4148b20771640b3f5129a312f9a770e21ece02b100d70d6b357"),
    "tinybrain-router-ordinary-copy": (786432, "fba60898fcfad7bd83a1d01d0371017df44edc9d82b7b2aeb93434c97229828a"),
    "tinybrain-router-b18-conflict": (786432, "7ce85e9af02c55dcdbda65dc597d546ed9b35c9f5878ae7da03bbeff875afd85"),
    "tinybrain-router-b18-clear": (786432, "d3d64db683cc0280a66a64fd3b855a9937463fcceeeb4b9e00e7fa1614877c5d"),
    "tinybrain-router-b18-hold460": (786432, "cf017cc633c95f58fc354ee6711c39535092698eedf79864d91e96a75fb55756"),
    "tinybrain-router-b18-loop340": (786432, "1e4c4bbdf466573c922b9f9ac55d39cc06573f3468baf32ed78bf1b1e1f9326e"),
    "tinybrain-router-b18-loop440": (786432, "659c8cbbc5888e264deb410d26e3dadc89e7637208a4de002558e5ac2c5d6d3d"),
    "tinybrain-router-b18-empty540": (786432, "421b2655943bdfab8e2664700babbac1a0e1c98f65f47dcaf7ce294690d6e431"),
    "tinybrain-router-b18-early0": (786432, "cdc516728fda414da1ebea3c806150bbae8b72cf3596a3cef8448c17445e91e9"),
    "tinybrain-router-b18-early800": (786432, "076d51c6e2244578046c8891d18a4417a5eab29722b727a221f6ff1fa4fa8912"),
    "tinybrain-router-prep-op6": (786432, "47875da2850ebaa50c5a05d998fd31757918ee391b91fe558bba2110ea3e99c5"),
    "tinybrain-router-prep-cross": (786432, "f3404dc0cc89582077dbe1162a7fd772ec31aaf71bd93a63a37e72ae585a694e"),
    "tinybrain-router-prep-cross-off": (786432, "c60d2dd5a0843f1de55eff68922489e4fa65313f93ba37347c427859acfcb3cc"),
    "tinybrain-router-q6h-ordinary": (786432, "5c5a41e845058d1f37d309e64de504bd1b99d060b65af1a670674bf1b0035709"),
    "tinybrain-router-q6h-resident": (786432, "ab432afe5e71db6a0dac19c563d1faab24a9e64047d6b83f4f9d2c08a3fde86f"),
    "tinybrain-router-b18-jv000": (786432, "253615ae4980fb8aadd7273a5e359ec0831d755d7f4c256a153c4aa260374b0b"),
    "tinybrain-joint-whole-v6-q6d-b42": (753664, "eda144b502730682d98327b18946cdf6e5711b0013ba302f72fb5ff7eb63e90a"),
    "tinybrain-joint-whole-v6-q6d-b50": (753664, "e1fb9be512d4ec9d35947cf0bd3f020e7e543b4bdf8a0f498867b9dbff138cd0"),
    "tinybrain-full-sd100-a": (770048, "00660fdc314a958705d9180b5ec339d0dd046731007aef755aa8745918c3c01d"),
    "tinybrain-full-area-b": (770048, "b50549443a510e0586bf04fa01c83ecb3f570f2e64bf8cc5b47b39c0f965b873"),
    "tinybrain-full-gap-a": (770048, "6a6b9b6acc10061b83b1a1cbe5cc9dab9eee7b486883873e181fe797771dbb84"),
    "tinybrain-full-ev-rsp-a": (786432, "1d6cae8e68b9ec74d3a10538933f4e3be5e4c86df80c524486ad0af0832ce6a8"),
    "tinybrain-full-land-4b": (770048, "d854b5326920656f2edde48c974caaa2ec183966c012c6a181f6332079d45849"),
    "tinybrain-full-match-a": (770048, "fc956549103fd1fd32bcfcf1bfb35a8caf4cba89b9a45e240662ab822a24fb1d"),
    "tinybrain-full-fill-b": (770048, "72d9c5277cc39ffc5e02ea4f06c2d38c5af8f6ede2ca7f755a8611d70d1401af"),
    "tinybrain-full-act-b": (770048, "305ffe1c4e65ae23ddc5c84713b3bc3fd8e5b15ba1e2d00f024a29fb8856fc15"),
    "tinybrain-full-act-bad2": (770048, "5e0c72834e86de2de6b2dc618d7cb646fe54459795351126e127e525861d5e92"),
    "tinybrain-full-fold-b": (770048, "b8b8ccd8f032723cbcb5950f2f0e6aa33e4eba9c7f0a568ea90ac1ca9df4f462"),
    "tinybrain-full-loops-c": (770048, "0038fd3aeeabdb5c5ab96932758d98f7cf6e5e441410cff89234ddba4e31368a"),
    "tinybrain-full-hint-c": (786432, "72aeebbd6f3089e7c6e83226338b28b58cd062cb92238e72d676d207152b73b1"),
    "tinybrain-full-all-a": (770048, "6c19dc11487a76991a4e5d2cd886d3f08aa3ab7329d4141176cab0c739484a88"),
    "tinybrain-full-wide-c": (770048, "956a179f7aeaacc47fede1f1350d653c63e7178ef9404d45ba3151a88cce9bde"),
    "tinybrain-full-early-a": (770048, "ceef3164f633e882e719460c417825b71f1017883d958dd45e4444f4c33b09d9"),
    "tinybrain-full-events": (770048, "0dddd86a1362d44861abcdd21cfb6356718259c49449f9c0f0f11c1020b9004c"),
    "tinybrain-full-pages-b": (786432, "2337d15187db5b55994d3a6059062c260143955a31ddc16168b22374caec6b08"),
    "tinybrain-full-quick-a": (786432, "0467c5580a9c00c33bdf3760c9647f8b3d7eb8e4b347e7da205ca4cf5cfddf9e"),
    "tinybrain-full-quick-m": (786432, "6ce1c6eb39daa427bbdd5a3016573cf92a2271ddcd6c07a372158f4ad15de2a8"),
    "tinybrain-full-quick-ev": (802816, "644af197d29490b354d77e13e12cd79aa2794785337c528782f84cb1c35aa9dc"),
    "tinybrain-full-talk-s01": (786432, "31084069cba8c7515f05447e55dcbd46a520e0de508198f7e381caad56283871"),
    "tinybrain-full-talk-s02": (786432, "631972c7c5765910f6ebd0444c5b695b6f605482a272ecf62c935bfae1963a02"),
    "tinybrain-full-talk-s03": (786432, "19b8231e8289561411cc32dc546acd4a9a1bd2617654cf71473556bfe6aec8ac"),
    "tinybrain-full-talk-s04": (786432, "e57a42c759bcfa1f6000f5fcc3d737da1d4fe604c70a121b16387542019656ba"),
    "tinybrain-full-talk-s05": (786432, "f9cf09bdc03165378591e127243ff062661c62be06959d0ab29c1ffda6e9fa7a"),
    "tinybrain-full-talk-s06": (786432, "5a6890534da462d7b90a2d125787bdd3cab1b38b033d423832d1567c56b0ca45"),
    "tinybrain-full-talk-s07": (786432, "28639e41b8c04590f3234f05f4d0c6b3edae35095214b2c6758da9db04f37e6e"),
    "tinybrain-full-talk-s08": (786432, "fc9418b4a655b3900c77ad43464349a0752c156409ea2181a74a9efd28fe6110"),
    "tinybrain-full-talk-s09": (786432, "01301c0a753994820d862a7d7877df8efd6c811a215f51d73b2a2973d99ccb65"),
    "tinybrain-full-talk-s10": (786432, "9089bce7be98b8956f95fc9b5c47e358d9510bb15b8c9295d260fde4c0f81ac3"),
    "tinybrain-full-talk-s11": (786432, "b1964ac0ecd4f37944aea0dc4cf75686d48dab6946fa7bfdee6cf9ea29826e96"),
    "tinybrain-full-talk-s12": (786432, "24cc0be81f8a05f20f90d30ab18a271387050731fe95545fa9377cfbeea4d7eb"),
    "tinybrain-full-talk-s13": (786432, "ff3bdc1db02b4eee9de3cb734b955de974628c08362f09480fe2d0ee83287243"),
    "tinybrain-full-talk-s14": (786432, "dfd7f424ef03a67bc8348cc793a21d953f68c8beaf9bd1400b78c3217fe38c09"),
    "tinybrain-full-talk-s15": (786432, "bf8fa1ae2f5d705383ad0afcd126d6cc28be1347bd9a4ed7502dbd90156a812d"),
    "tinybrain-full-talk-s16": (786432, "b1d05afbde56d2ebc9247f8d951673c20dcc5156d1242ef143e46f1cc24b70af"),
    "tinybrain-full-talk-s17": (786432, "80b557a6871a9e66b5e6ce4c24d8c90f1816ef767fb903aaea1030f2d212d51c"),
    "tinybrain-full-talk-s18": (786432, "4a8428965f50fa2b1cea9f8df890dfe528faa839a9ae911ef52a5b3785539982"),
    "tinybrain-full-talk-s19": (786432, "6be809e1fe8c3d3948ff3234ca3f8e34d0a044ba86b0702cb66cd02d3c66f291"),
    "tinybrain-full-talk-s20": (786432, "74108df1efb18eab2b7909e33a8be41039fcc6e9da43a464007d333e7b90edb1"),
    "tinybrain-full-talk-s21": (786432, "e63ae8274a8c478a25599ab9cd6d0205afd396bc4d9a70cff611943b1993a1e5"),
    "tinybrain-full-talk-s22": (786432, "7466f6c93e9e6c250a974949bb337f3b3b5700526823d3a1ba11cca9e742dfb4"),
    "tinybrain-full-talk-s23": (786432, "93e051d6ba81a37f3c2a9f8fa2b5fb57c895f00b587e0a8ada1613dda5a71c7d"),
    "tinybrain-full-talk-s24": (786432, "32cd204c6abbc3b1ffba0cdc4bb3e731032ff04f3b5daf687951f8260f4cc9df"),
    "tinybrain-full-lay-full": (786432, "1d1391cc9580522b2cb874223db78c19251c7887ebb8146a11407819e0a10f23"),
    "tinybrain-full-lay-half": (786432, "8bc211b13bd08c62bd7c86049bfeef3393f8c0d935d36020c9b7856cbf47e3c9"),
    "tinybrain-full-top-d": (786432, "188fdffdabf612e3971e102893daf579798299e45e9dff342c9f58b403352891"),
    "tinybrain-full-top-ev1": (802816, "02c71610d3cc91777e4e75d50851a013b033f624f2bda34a1b55e0e2d2dbd55f"),
    "tinybrain-full-top-m": (786432, "eb6f3975a2d353207501f718b96e578a412f6c0e68241a44965d72d051f7a228"),
    "tinybrain-full-ttalk41-s01": (786432, "176cc2c9e88fb467cbf1ce7cd138c895a2151428fdeeb94f594c92bc96bfd389"),
    "tinybrain-full-ttalk41-s02": (786432, "bed4c08574fc198b94ac1f1d55f6c4617e8cda6355fef745d2adcd38e0f3981d"),
    "tinybrain-full-ttalk41-s03": (786432, "b538b4d5b54e9db3cabbd8477d80c8ed8e6ff1f6df17eaef44b238921d08d973"),
    "tinybrain-full-ttalk41-s04": (786432, "26d0fac4e568616a7bcbde41f14279d45c4dd31908b28823436274126241ffc2"),
    "tinybrain-full-ttalk41-s05": (786432, "d02dd13c1e7c3ca5f725601761857e0dfa15c07e9ac4c732e4b79a7bf9e3ac3f"),
    "tinybrain-full-ttalk41-s06": (786432, "adb895009216e2823b252b843aebfa385488587f8dfa50b3d1a0dc95e6533071"),
    "tinybrain-full-ttalk41-s07": (786432, "d8fc3f5d4a5979fc91eae9f3247116a7128c06561e9b261dda68ae01f00ed239"),
    "tinybrain-full-ttalk41-s08": (786432, "302ed953c76d0fef7e973ee624303d443aff4cf201b900b8b2f043a6f7ed20e0"),
    "tinybrain-full-ttalk41-s09": (786432, "31a3b4f9ab79b19ef9f1af5068cc42fac66c81e3bdd0d2d62550ed811ea44448"),
    "tinybrain-full-ttalk41-s10": (786432, "f4576cf2f0ca98eac3d2f24807c3a9b09e5b1152a0ca9faf02eedec587d5bb26"),
    "tinybrain-full-ttalk41-s11": (786432, "87567df44868ad95778c07c83ddf7b53380a9637f8f9432b005dbf54f51f7110"),
    "tinybrain-full-ttalk41-s12": (786432, "e1d30223d179e429ee531fdc52fddc03c1e0192820cf4a652cea802883503e41"),
    "tinybrain-full-ttalk41-s13": (786432, "658596f96af9e23cd7f6430fae05d1092d9e7dd6999d0abf09e69d50ff63cdd8"),
    "tinybrain-full-ttalk41-s14": (786432, "404570524ab927aa4b3d7049c4e2e4fed65aadefa355c9ca128dcd4321a3b204"),
    "tinybrain-full-ttalk41-s15": (786432, "8e4760e6e07842796ddbca1ab6f18aa3c1f33040fbf430bc0fb53b0a2e44775c"),
    "tinybrain-full-ttalk41-s16": (786432, "e951fffaa0c1024e29e773db2e5c26a093e232c924a6946499e5daedcdbfc137"),
    "tinybrain-full-ttalk41-s17": (786432, "48d86e14204cb721e69f5d090e0c0404edb70235375803a93069481cec34f84c"),
    "tinybrain-full-ttalk41-s18": (786432, "cbbedb3bcddb093e773af4b8b8d40349b504e1633525e242e8eee7e7bc811cda"),
    "tinybrain-full-ttalk41-s19": (786432, "eec694ddb69ef37cfedf2774970f89c06bc53de5731d6571214552ed7ee80f0a"),
    "tinybrain-full-ttalk41-s20": (786432, "85e810c77e7958a4bccf959ab4a0e51a08084647cd2f6325410f9cbbdc8d7bf0"),
    "tinybrain-full-ttalk41-s21": (786432, "dde14a06a89567d554359dd69cc32712f7dd687a70de9687d142cd71fdab8b0a"),
    "tinybrain-full-ttalk41-s22": (786432, "84410a7e441b0d0b1732fd82c823022ebbcfe4c3f7e934eac8c0927014e8c7c1"),
    "tinybrain-full-pv-k": (786432, "63ac6e808351372753d95f14b458a11b9f6793fcdb921f9ab402491f0764ab49"),
    "tinybrain-full-ov-b": (786432, "7b7c4050e2fcf6009d4162b710c0bde798dfd24655f1a08851f22335c9abf40c"),
    "tinybrain-full-ttalk41-s23": (786432, "9764271f65be53098bee1563d14dcd1bafe8945748767f7a7efe791a5ea91ae9"),
    "tinybrain-full-ttalk41-s24": (786432, "85bc6d11d8a76c682df3432f0ab08d00ad83e344b7f487589c223a9d289d9db7"),
    "tinybrain-full-ov41-s01": (802816, "fe09ce676c6f768b5b12f0d50992511e59f41d802a26771de6da03a04fc8c555"),
    "tinybrain-full-ov41-s02": (802816, "931a226b3c8e72dbde933f6384234089bf1b40ac3e7a7bb7ba442cfdafa6c433"),
    "tinybrain-full-ov41-s03": (802816, "f5a3915276551726f2daebbf69d7f949f516040b1330460ace7fbb179aecc3c9"),
    "tinybrain-full-ov41-s04": (802816, "613eedcff0864d732a223024cb6d6a1bcf0852a41d774b4526c953626b327cdb"),
    "tinybrain-full-ov41-s05": (802816, "9433ab7218c772a27c28e0b36c00af75c6e64819f81ba02e304d13d28027d2b2"),
    "tinybrain-full-ov41-s06": (802816, "b8447bd38535482739149b823e382cb57b0306e3ba616e381fd57145e0a4bb74"),
    "tinybrain-full-ov41-s07": (802816, "fc974a6a83622ad00891341bfc8a86ed24ef601ca71f8b62d022c67aeca9ea95"),
    "tinybrain-full-ov41-s08": (802816, "f0001237cd79f1e7510ada607d64cdf35ce6274f578f2073143a6e83622d7422"),
    "tinybrain-full-ov41-s09": (802816, "e4464076db72602e8dde02f984047631ad586bef21ff1edaf39bb695236d9422"),
    "tinybrain-full-ov41-s10": (802816, "a2b22ecd3a4aea3a912ae74ef184241993c299fd079c62361ff514cf58443f24"),
    "tinybrain-full-ov41-s11": (802816, "db9ff8b8a1525ae6a045649cbe143b81aa7b33a4b5b66bc1030f6d43d82fd514"),
    "tinybrain-full-ov41-s12": (802816, "9164f9847577ec239c4f604f9e41cc0daa69195f87f347465d94c1ddf95e4558"),
    "tinybrain-full-ov41-s13": (802816, "f79a0207ec3421fa9ff3adff9060e6465c2e5149f958988929f21b5e08a802fe"),
    "tinybrain-full-ov41-s14": (802816, "39b563b16192597c5bee48d815f338325c7962248dcdedbb6f6f232038bb6016"),
    "tinybrain-full-ov41-s15": (802816, "d6acf77d7d90cde6a0763ec8ea03da47d1ea4c0ae6981648b06f58d74de2c72f"),
    "tinybrain-full-ov41-s16": (802816, "8e257589c645ea754929b4e2adf69f5cdfe1b9e5344def45dc13742ddffc9752"),
    "tinybrain-full-pv41-s04": (802816, "e7b83fe60b4d1cfe3324efa8c259e6f09c88a6faa1a43b37e7cecf21b487bdb2"),
    "tinybrain-full-tr-a": (786432, "1a7f0229381e05e873470d2362698db07a52998e3b7f60044ee5bc1d362ddc55"),
    "tinybrain-full-ov41-s17": (802816, "302cda36c01aa6369dfc73c49ea6b82c83441271c84a13ddfd6a0538591d8b52"),
    "tinybrain-full-ov41-s18": (802816, "6805fdc1dc6714abe985de7509e8be625e901359b4eaf8554f5cb0ef78425096"),
    "tinybrain-full-tr-d": (802816, "3b5cec5a5c2254a443be6a315bb485e0f0b56b066c42bf5d2933b69415ed6e32"),
    "tinybrain-full-to-a": (802816, "d8fde2b01eb8c0443fb2db7c3c915b2a9766abc5e092bdffa5c7df7c5aff2927"),
    "tinybrain-full-ov41-s19": (802816, "b7c5c9364db58b5919728843ad41a70a06ed9bc25c05813a2559824c34ca49db"),
    "tinybrain-full-ov41-s20": (802816, "58b249426b5e62e62774ed8457dea0bc36c92c6a8d9c3e302f2e02ecd316b0ed"),
    "tinybrain-full-mid-a": (802816, "3e98d48c3356ce9171ba2883eef1bfd18122bdf8ae03d5e74b154121f8a4979b"),
    "tinybrain-full-ov41-s21": (802816, "95287e4d5ed2e57d90026cc424d88d4a78f4ff6713e3100d995249aa956cb926"),
    "tinybrain-full-ah-b": (802816, "5ddb2644e332464c4c5bf14f3a585e297c21e1afb09c5eac232853497e59019e"),
    "tinybrain-full-midq-s01": (802816, "d3656c38c42a6f7d3e39482e39241b78cf2b32048308933795e4ba69d6fa5b23"),
    "tinybrain-full-midq-s02": (802816, "1f46e311a47f70c55bcfdf627b6d5c258cbaa04ed6c8fd956cf6acc5d45c2e14"),
    "tinybrain-full-midq-s03": (802816, "12e538f29d06afe384a9a6655bd11d0091fece30bc4f56a0de29d4fa4f646f78"),
    "tinybrain-full-midq-s04": (802816, "86075298609d731d3440e78f62d79b06101a012ee397ed01c5030842700a26bc"),
    "tinybrain-full-midq-s05": (802816, "bf62cd083e6c4e3961caf3ac000d8a2113b45137fd8ae936332fb8ca3150aa8a"),
    "tinybrain-full-midq-s06": (802816, "078e3b7a57fc7b7c059fc59ae2dea40df8df841a42a80bafa4b0fac7c99bfcff"),
    "tinybrain-full-midq-s07": (802816, "84375a0d69ade00f8d9ae4a96e46cdbeb83a9388a6a8e0a60819f3e3d44bad03"),
    "tinybrain-full-midq-s08": (802816, "a43d66914036bcb9cbce710dfd5d5e75638fd22bd9977f8640ebad4abd48a637"),
    "tinybrain-full-midq-s09": (802816, "b57c7448625311496e07963192b8c90a4116f87f2e4e3c64f993027cadf72073"),
    "tinybrain-full-midq-s10": (802816, "b0f50a3630a329bcd9fb2741266ce34e9b5d03102b77d8be1473966e53763f27"),
    "tinybrain-full-midq-s11": (802816, "0826787464dd35e4482f5464b21a04f1acc18f7e414570088541a1e298a411d3"),
    "tinybrain-full-midq-s12": (802816, "65ac5cac6222499ff957b8c908aff4b1c52bec695da664d64e7395f32c4e0fa0"),
    "tinybrain-full-midq-s13": (802816, "117108acc7f9030c7faf8622ad02d0d80bd59d5334820a62a2e3c99d90fc7820"),
    "tinybrain-full-midq-s14": (802816, "a1338651850cf6dea9af658fafd35b6e740f1ef5009a0b1a6fbbe33aa9239670"),
    "tinybrain-full-midq-s15": (802816, "9c8605b961646644db57dbe296f66165e4ad3a9597aa69c5bb218bdc48ed48ba"),
    "tinybrain-full-midq-s16": (802816, "d8263446ad7c4d4acc43d669d4189cdd04ccf5398971f2d23a7f378a444b8bba"),
    "tinybrain-full-midq-s17": (802816, "728ee0f8f5cdab5480ba705c8303455993b8838b110a6f9193eab89ac1dcdefa"),
    "tinybrain-full-midq-s18": (802816, "4f573c132343febfd63b8daad334473d833762ab922e9864bd7a614b7c599be7"),
    "tinybrain-full-midq-s19": (802816, "b8a9b6bbf6758878456be90992cba8fcc51efc79ab222140b26b0de0c7f0ff85"),
    "tinybrain-full-midq-s20": (802816, "bfe2334f01de7527a2c77ce1d8c59d7f2dc4f205c38afe91543f5fcb3c6164db"),
    "tinybrain-full-midq-s21": (802816, "0b4861caa76a64324ac73fa555bababdc95682b73cca94f653f800caffd33ff1"),
    "tinybrain-full-midq-s22": (802816, "df9cf56fdfc107d35508a2a487a4752d091af77dfcfeab926cb03a052dc691aa"),
    "tinybrain-full-cpu-f": (802816, "ea139978cc3afb94662cafd792cc655e3899316b318a337640a728caece056b5"),
    "tinybrain-full-midq-s23": (802816, "c7c31d32645d857ba834ed09a8e1af4ae4fb69c96f0267073c7fbde0083b0b62"),
    "tinybrain-full-soon-a": (802816, "176eb66c1fc2dd07a195c57d14e5f90feab34f87bd57ce5cfe0fc927075cbe00"),
    "tinybrain-full-midq-s24": (802816, "eca97bd69aebda727b76aa7427b863d46b1a2858c34ba507e59afc8d66e6183f"),
    "tinybrain-full-soon-b": (802816, "46efdaeb8a72fd4d4b1d651d10c74d98416f614e1261667b4756ec709fcf057c"),
    "tinybrain-full-p192-b": (802816, "2ac7590ee441a7e2028051b48b7961f320c51bf3f22e76379e293909dbb521f3"),
    "tinybrain-full-p192-s01": (802816, "676a9ad1244b7f7204985d907a4ea825ab343267e115d330362aaf132e012eb1"),
    "tinybrain-full-p192-s02": (802816, "d5529125ca002c83eacc0c4effeb8cead83c0e2f07ba36704e2db7edb291c377"),
    "tinybrain-full-p192-s03": (819200, "ab094d6470cd5d16e73ea33ae86fc1ee8a382db088e83dce0207454204333347"),
    "tinybrain-full-tight-e": (802816, "efa67c4e2ce2016aa9764cf62c018bc8e1baf7812acb53d6b2c3dc4296e24a92"),
    "tinybrain-full-tq-s01": (819200, "fae9570832f481a8169bb6c722972ca042b99739c76d583394d99da21773f840"),
    "tinybrain-full-tq-s02": (819200, "bf0b33b235f40a0b3f20830acfbcae4f3942955b3dea1542c6f0bc544dda45e5"),
    "tinybrain-full-tight-ev": (819200, "6aa4b90df3c8b6f765d9dc0402b0371cdffe27d25a3e47fd68095919cf95c043"),
    "tinybrain-full-tq-s03": (819200, "007dcaf5a4d0d6145689fb4d8eb3af6089d6518d8ae0ffc6b79dc420fd1c4f05"),
    "tinybrain-full-tq-s04": (819200, "8c61fc30412bdf9068ad7fd5b339b36b0976dabe067d899fdad7efb225f6e2b1"),
    "tinybrain-full-tq-s05": (819200, "d212e2247c0e9ab87cda333c1813072489a494cc81f5f0026d180871d6ee35fd"),
    "tinybrain-full-tq-s06": (819200, "4b627d0547d81d4cf4e2103ee8f1444268c8ed5e2adb58c2b931c0ba1ce20674"),
    "tinybrain-full-quick-b1": (802816, "606b57327642f33ce91ace67a66ea5bf05d8e1684c5e761d12dda29dd961d2a5"),
    "tinybrain-full-tq-s07": (819200, "6f7621fe09028d2bca436ddaea2b9ac5302fb8cc4a0ce57c6329c6b21105c05f"),
    "tinybrain-full-tq-s08": (819200, "d0c2fa9f3c48b7bae0134a891d586e8d063f436094ff0e113e79babdb08061da"),
    "tinybrain-full-tq-s09": (819200, "9a187a7c0be871235f113eff050066cb00443aeb2c15f74cac360069184e5687"),
    "tinybrain-full-tq-s10": (819200, "221703af54f2de1fdeafe11bc3b001e74b43ac1ba6e0785a7760b2471f20fcee"),
    "tinybrain-full-tq-s11": (819200, "57c8bea8e5ec0ebb14ea1f21c548a42aad31312983c694e8700fd281d3edd178"),
    "tinybrain-full-tq-s12": (819200, "727786b84a37cb79c5a1f8eaf2836cefe9484b0ac32cf71dddc2c064f4d595d4"),
    "tinybrain-full-tq-s13": (819200, "87be29f3bd1dc2755d3c7619450b2de77c3c3d57e89a54cd5c8a37da8eb0f9e0"),
    "tinybrain-full-tq-s14": (819200, "6cb5108fa3d91dca171e9585c96cc0a182ff2caf6df3e8f4e2d538e813b296b0"),
    "tinybrain-full-banks-a": (802816, "f33e35d40cd66f6d5bd24d06a3741d45ad5a2a6f54f0f36166cba205a2726606"),
    "tinybrain-full-tq-s15": (819200, "95a51d2c9b6aaf08b9a781a44decfaedabc68e35ec91c34c1ff5d2bfdc301dcb"),
    "tinybrain-full-tq-s16": (819200, "480151b78a9c8bee52104025f7342dcebc41552b3214794599be7cb541592594"),
    "tinybrain-full-quick-ev2": (819200, "d74c632ae3c902310573a331cbb8709ce831737faf252298fd3fdfcf80ec60ed"),
    "tinybrain-full-tq-s17": (819200, "c1257dd2e96262460fd3eb4ad3e0daaec0ada187b33d396a985536ce6fcf0c04"),
    "tinybrain-full-tq-s18": (819200, "8e8f3c7de19b0f26d2be80cee4d7a1e01aaecd72ba0009310329990bd69586c9"),
    "tinybrain-full-tq-s19": (819200, "44be980e7b46aa3813bf81e7ded540087c535f4d0e0458c5eadf5e73e9389849"),
    "tinybrain-full-join-a": (802816, "f0f498d8e287bf93603876472787d30f49fa8a3c0b4c42401b64c31d72bf8bbe"),
    "tinybrain-full-join-ev": (819200, "1b3e9b1356e21c4b3c611e4198225da6d09389ae5bb3715edcd45b7133c94d46"),
    "tinybrain-full-tq-s20": (819200, "a6465beaf1c3d4a98d6f617b2ff6b2e441f64314fe41fe16dcecb2be719daad4"),
    "tinybrain-full-tq-s21": (819200, "49b2d07bb86e7bde1b6300dd5112a829caef77546b8c65f08a731631b2bf21e2"),
    "tinybrain-full-tq-s22": (819200, "317459e8b5d281be0bf811a629d05042ff79e1d909a64ab512a21d7ca9816a0e"),
    "tinybrain-full-table-a": (638976, "2d727b48175b38b45bb1fc043016ed1e2636ed845ee54bb44a9a9aeaa5e46282"),
    "tinybrain-full-table-ev": (655360, "301f9d37cdc51edc32afba462fb6c45f2ee3e9c9a643688b88c8bcd7816cf123"),
    "tinybrain-full-tq-s23": (819200, "41a28f201d632da13d508ce91248fb84a59ff5414686ec5bdbba22fe8674d366"),
    "tinybrain-full-tq-s24": (819200, "7d47ca59ce35f0d164ce6e2fafd51be8c8cb86a4d06832532f9062af344bfd23"),
    "tinybrain-full-batch-a": (638976, "db4c6eab372111b4d2eb3cb8ea7c0e059e8a856dc309e723611c5835532f177b"),
    "tinybrain-full-land4-a": (638976, "c253b47015e3713b093186925c573ccb5068d517a7e5ac9b917c6e524ba11b01"),
    "tinybrain-full-table-x": (638976, "3ac6b6bce6b7847dac4db029dde303725f4ee72c8aab111860b0f9601e77b6ae"),
    "tinybrain-full-table-s28": (638976, "7e76325be2aeffb30205fe558c7125f6f61ad9635244cfd3952b24a4b6bbf9ae"),
    "tinybrain-full-final-a": (638976, "bfe3062117d1dfbd40bca83fe138cf71c61f07870b8d7d3782497576b6d295f4"),
    "tinybrain-full-final-s01": (638976, "6bfb422893596e2f3717e2443834d2690d7faf841b6ff60aa4807fc23edeb0d1"),
    "tinybrain-full-final-s02": (638976, "473ace7e45550450434412bfc2abf34eed1e229be3cd13dad671c8e6404518fe"),
    "tinybrain-full-final-s03": (638976, "b8780cfdaa1253281a8b9e9e40324bd7129c1866eb4cfb0c9844d8fb0685c37c"),
    "tinybrain-full-final-s04": (638976, "d49a599c900e636f4391a539d4beda3ee9e37f3ed5fe1864777cd400021cf7bc"),
    "tinybrain-full-final-s05": (638976, "4cfb2d944ed62be1583c90214f6f2e85c046a5a878dc668682944719db934a0e"),
    "tinybrain-full-final-s06": (638976, "2cbb366220854745ebde24afd2800dd17f1bb88975f106641f553e6a09976085"),
    "tinybrain-full-final-s07": (638976, "59e5e2d7c39d517ed5cf575d01a39f9626c9f9f8cf154f700a610bdd5c57c353"),
    "tinybrain-full-final-s08": (638976, "77c3da221c46f8d8c9454b3f65e1e34cbeca643333d71576353912af0d9da60c"),
    "tinybrain-full-final-s09": (638976, "b619629b633457574142ecf1731295df90a1a617b2ddec15ec648fa120817925"),
    "tinybrain-full-final-s10": (638976, "eb6f57852d0406905afe3abcba551fd65d2a21c10048d0e70658a4f8fe0b3b0f"),
    "tinybrain-full-final-s11": (638976, "5f6020ebf78c7a3ba3b65ac015d08ef8628366001d9a7f72715b1e39943edf28"),
    "tinybrain-full-final-s12": (638976, "d03d192554f24cbf582bf48afdf4bfd65d873833a92383500b4fd39f6b1c1a5c"),
    "tinybrain-full-final-s13": (638976, "fcceaa758cdc1974a39481e35f476059db8ee780f999d9ec9160e05004033b8c"),
    "tinybrain-full-final-s14": (638976, "ddaab84290f1ac2bc16c57f48c4be562f4600231674aa53eea1e3257dc2d2e3d"),
    "tinybrain-full-final-s15": (638976, "7ae33c7f6840404a706041263ca623a401b2f99f98ed0dd991b1e790a4ca17c5"),
    "tinybrain-full-final-s16": (638976, "adca10087a53307c94774dc82ceb9809c1329b18a2b27ce5dd8b57c4d03fa902"),
    "tinybrain-full-final-s17": (638976, "a50f1ba3a3f5c9c8fddd35d2203d5a53b938e124fcce55f59410603c4ea21760"),
    "tinybrain-full-final-s18": (638976, "c576bfa709eadb0546216f69cb8065fe2ccad9ca7aed57b9d006c364fc340afb"),
    "tinybrain-full-final-s19": (638976, "e4abe8329488ca2610c7f579bed54a0c0a148d0816461be3e6a0849e43738b97"),
    "tinybrain-full-final-s20": (638976, "9c291cd21d5b52aec30a61822bf56161949b16617fbc10ab7c52487efd5b056a"),
    "tinybrain-full-final-s21": (638976, "acb37f42b4f34e07e440d1b02c99c8234dcfc419363aaae17ab66ade9a958b02"),
    "tinybrain-full-final-s22": (638976, "7949d643b758e29e1295e287027c12e682e8b223b1e2ae1020f18693c15ab9c2"),
    "tinybrain-full-final-s23": (638976, "cdb0dad3006c108653e1aa0a70367ce85be6eb2c959403e8a0e169f08bd14803"),
    "tinybrain-full-final-s24": (638976, "a78f9bef032d97301833f3732fea5381acdf92f31e000952ff9d2978d21e5569"),
    "tinybrain-full-rankf-a": (638976, "f12db69e95d70120f9ff7fcaeeb45181b9e48b7d213a4fb923f0c93d1acdb9ae"),
    "tinybrain-full-rankf-s01": (638976, "7db8aa9a51ba13dc7a84f9e3cf47a33bb4923daf673ffe0f5db4a95d8d9091bf"),
    "tinybrain-full-headclock-b": (638976, "4f3f5a4dc26c83c50edd73aecba660a9c0ddf46204c9652ab188a4273dadbf5c"),
    "tinybrain-full-rankf-s02": (638976, "e5b3f7851a5e33e237a643e59d5a14680cda2851fca3954bf4339470ce2a6b66"),
    "tinybrain-full-rankf-s03": (638976, "7899276e7fd1fdd735a323c790905b8341b3a6e398e8b71090a40004767f81c3"),
    "tinybrain-full-rankf-s04": (638976, "3557529c7aaf82f60df58c9bdd901275811c309005d97e73f7fb2d49e69bebad"),
    "tinybrain-full-rankf-s05": (638976, "1649ec9418bb0c39699ee69c197efa35c22ebd40679d19f6aa16bc5d5ad89f39"),
    "tinybrain-full-rankf-s06": (638976, "2d9d9bbc6c635f7264cfaca3bb0def725d72f27cbf8b4fb39e440f943388157d"),
    "tinybrain-full-rankf-s07": (638976, "c98d60196934c8e25be416a4ce97e14b5316ab8b2c2e379ebfd07e750621fa77"),
    "tinybrain-full-headclock-g": (638976, "610fc32b962b7bfbabe8b12d5c1869a155abb418be6561e37bdfd32f1a16134d"),
    "tinybrain-full-rankf-s08": (638976, "a9fb02a776008a1566d0f277fb632df4279d02b04390c97573e71367b3e1fb9d"),
    "tinybrain-full-rankf-s09": (638976, "55440940c92770b8ef337fbc7d3d915e800f8cd2f82298f43ddf5519e3973208"),
    "tinybrain-full-rowfast-a": (638976, "c8343b0948a27187a44121949d26dd8f3c2c27feda25810e2e9ea892cd0e3dac"),
    "tinybrain-full-rankf-s10": (638976, "c2aeed7592c5390e599f15c001a1667a1f04723ad2ebedcab106f99322ed7550"),
    "tinybrain-full-rankf-s11": (638976, "2782e7e3789a79f0e52d579451b3637473ce9bc82091b96d403627d17b495525"),
    "tinybrain-full-rankf-s12": (638976, "6fb5fe0dbf5d566c643a0eff1022f447b0fabf28e519d877e7c43801297549e1"),
    "tinybrain-full-rankf-s13": (638976, "af5dca5d3a69666fc7d07f6ac6e6e5f7ec4e9f8858143696a8b95d7945bd3003"),
    "tinybrain-full-rankf-s14": (638976, "880f50674bf1b3df28d98e615a8901b2b7dbc670ad3cfa2363207906783106c4"),
    "tinybrain-full-rankf-s15": (638976, "5c7371acd3daf81a0f1cda256c3cb9b56d975d358484cc19d86277c916e432bb"),
    "tinybrain-full-rankf-s16": (638976, "8911a115838f4723984135cc0bcfce69e5d6191744741c4a923b925425d72778"),
    "tinybrain-full-packed-a": (638976, "7a7c4ed4ef7d7a76f1f64e801d3c831e8dad850aaa961ef321fc092ccf2966e9"),
    "tinybrain-full-rankf-s17": (638976, "cde44d044884329bfe5a052311b7abd7cd51f60d72c50f7baacd07b06f49da32"),
    "tinybrain-full-rankf-s18": (638976, "d29f2e1dcdd4ba23c22a7ac7ae334a8ea1616f1f904f2d7dc9a82bd65610802a"),
    "tinybrain-full-packed-b": (638976, "cc3920ad21997e3ab62bf65886e8972380643e5596ec8218b929a39f4d22062f"),
    "tinybrain-full-rankf-s19": (638976, "631068e73920ceac5750fe27a28e74c0ba261c764cf1918f9a0475e5342e08e6"),
    "tinybrain-full-rankf-s20": (638976, "84c884937064e00188667c4c3765560565e3dd3cf9edca7db076659819c40361"),
    "tinybrain-full-packed-c": (638976, "172b502fa3d989eeb55b9f891fd167844add5e951fbfe1448670c2fa16c4f861"),
    "tinybrain-full-rankf-s21": (638976, "2a40885c6fc5e4668cfd7d2affb0a837e53d34833d9d097a72e67b65bf98dfac"),
    "tinybrain-full-rankf-s22": (638976, "88d8a7c8d9fccad4f3a4a786d119e3f82bcec6e8cdd7536c0da6d3c85c308f85"),
    "tinybrain-full-fit-s0": (638976, "92b36ebdea7e26d9d6fdf7a6d3e08f0d9c7f86098a2f0b8e54c20b04961d67c1"),
    "tinybrain-full-fit-s1": (655360, "04d2cbfe49c461e92f4f5a3523edd9657d21056841efe78befd7f707d8a21d20"),
    "tinybrain-full-rankf-s23": (638976, "0b63dafe7445dff87e0d420b02d1acdf3a729e962bba091599628ef1bfdc6361"),
    "tinybrain-full-fit-s2": (655360, "a530dfb5b3e4c7333b21dfd7988658e9dbc538d23b2fa620a52fb654d34b7bfd"),
    "tinybrain-full-rankf-s24": (638976, "6ca3220a2f1b7acad11d8fa43cb7976425b012691d5f614bf2d53444d8a8a579"),
    "tinybrain-full-fit-s3": (655360, "af1fc7a190669982f678bb705e6fe45edc8bd666805c56ad028b522b646927a6"),
    "tinybrain-full-fit-s4": (655360, "1e1f28b3237f85d7e0699c5ca4e5a5ff52fde195a7418ba931fb5f41e025d499"),
    "tinybrain-full-fit-s6": (655360, "19db74a1071cf3ee61d91b2b8c238907aeffda9a43476818b0b97456470a5203"),
    "tinybrain-full-fast-a": (655360, "af1fc7a190669982f678bb705e6fe45edc8bd666805c56ad028b522b646927a6"),
    "tinybrain-full-fastv-s01": (655360, "b90862467cf96624c63a8f5cd21254ac6ee37fd6eba74b81b3ed921e89c8e39e"),
    "tinybrain-full-fastv-s10": (655360, "e7fd98ef81ec7cf242bfc305e41609085065821a0aac13914ed753c56ed4b568"),
    "tinybrain-full-erows-f": (655360, "3b2bc48340dc97b5259b7305b21f37a3015bad8c29f346acfb3ac8f9d49828fe"),
    "tinybrain-full-fastv-s11": (655360, "e317ccdf3647cd9dc02e7fc2b37fe4802d97ca8b020c68169bca75152f7e8bba"),
    "tinybrain-full-fastv-s12": (655360, "481fda4e7070913787d885e9bd09befa73b8e753b1388094bcb5823c13ae388c"),
    "tinybrain-full-fastw-s02": (655360, "c0b8f49666b66b55b60f195e4c5f7b6c441a18bf3a606373a928230672fd8e3f"),
    "tinybrain-full-fastw-s06": (655360, "b50a470da226355660f5248350d8245ec413d6fa169b10fef8e9ec7f848ce1af"),
    "tinybrain-full-fastv-s14": (655360, "f83065181bdbd94cab84bd44d5c401efbc095563d18a6736ca73918e1715a259"),
    "tinybrain-full-fastw-s08": (655360, "ac7f15f02ef660a7a61b2dc9963cdcb8bb9f2f3cc93ffbe11133418e02edc55f"),
    "tinybrain-full-fastv-s15": (655360, "c478a4240a778b39491675864f858d209bd4fbd88b31b7f147119f5b3782f177"),
    "tinybrain-full-fastv-s16": (655360, "13e5f9e3ca90026d106dd4153aef7e25a6d3112280a51fde9f8c574852dac9b7"),
    "tinybrain-full-promptq-a": (655360, "2e675a40db998922f1ce263578447dc43e621fcb1671007c813ddb7df41eff95"),
    "tinybrain-full-fastv-s18": (655360, "6259244376197c1924437bb8424256dc489ed3c5781efaba0979dab2b40c64e6"),
    "tinybrain-full-fastv-s19": (655360, "0e936801de45341cc72a7ada5e587c317b473efcab7bd863e36df852cf9307da"),
    "tinybrain-full-beside-a": (655360, "125f489127d5c1b3745e77f07a0d1a84384af295aabdcc2bdde8b5ea1b0b0366"),
    "tinybrain-full-fastv-s21": (655360, "210e4dae4cf660fed675ac132ba39d091bf5579fffbe26c029730f2e84784a40"),
    "tinybrain-full-fastv-s22": (655360, "5ef2dcfda62ac09719e4368c79a1449f584989da2883e0300b2a1c94a0079c7d"),
    "tinybrain-full-fastv-s24": (655360, "e5e275574462e2e7296ede9eb80019493d727f052626ad4742e920d82430701d"),
    "tinybrain-full-beside-b": (671744, "7c3488a2e7d86e4efbd78a5545d53a816eacde3f2eb11c288e95da47a4b5be99"),
    "tinybrain-full-beside-c": (655360, "3864acc3d0489343f8903ada9fa739b17494fcb482fd63213c8fdbb9afec840e"),
    "tinybrain-full-beside-d": (655360, "19cef90722bde357585184d7ec2303b9dd7bd205b5dc0253e2673b1846096cfa"),
    "tinybrain-full-ahead-a": (671744, "7142d6969e944140eda627817b05f2001dd4d29721d1dc5849c0cd3f6f9543dc"),
    "tinybrain-full-ahead-b": (671744, "b7c7289f9c832b61b3c81df8fa0767fd5367841c35eb301542cdda0e66b7d46d"),
    "tinybrain-full-ahead-c": (671744, "607fb0d7931157c83822f7fd16482a019911c9152b65bf15919be5292694eeff"),
    "tinybrain-full-ahead-d": (671744, "2eb4dc8fd38f567f5defce16d7f24d4825e95fe1611acf8713bb89d118fe85bd"),
    "tinybrain-full-ahead-e": (671744, "e6e36aea0d9a48ad9620210995aa584c6bb3c4999324cd8336962f292faad4b3"),
    "tinybrain-full-flow-a": (671744, "29344427356f0128a1f3961674c8181263e3d6c5e8b8c85651531861bec3d192"),
    "tinybrain-full-general-a": (655360, "92959686621c2fa8b87bf9cdac528bc1baa7ba71cbb88a63e9542c2673420f83"),
    "tinybrain-full-flow-b": (655360, "5485a7c6758cf96acbb7673126c0dbd555c060c93543b88802eddf18aa29c0e9"),
    "tinybrain-full-flowr-s01": (655360, "e821a868dbf3a562448422bb7b8c29c802a262ed442ec34669d6d2bb01634bc3"),
    "tinybrain-full-flowr-s02": (655360, "3d6f8cf160e3c153be069585d57fca22fcb39ea418cd9bb2a89f2af6b83ebf8e"),
    "tinybrain-full-flowr-s03": (655360, "93c9bd49124fc6de284ef75420dcc7a3c8ccb2c386ecef8ed5d7ab5ef1051380"),
    "tinybrain-full-flowr-s04": (655360, "33613dd6a83ebae741237d9a61d891712cc564c82a1b548f3161d50c5315defa"),
    "tinybrain-full-flowr-s05": (655360, "e32cc499360223ece076f0598b14b293ffd460e2b36d1e692d102f6f7d8daecc"),
    "tinybrain-full-flowr-s06": (655360, "20e15f4b1ac3fe78ae93e59fd5f99824c1154641ffd2ed15c4e58e3c29d586c4"),
    "tinybrain-full-flowr-s07": (655360, "ddcd1deea9009f2d9954b35270a6c88568276ecb90174a34bd475bbe8e43620b"),
    "tinybrain-full-flowr-s08": (655360, "a28eae4ae81ed5b202a6d96a3615be44f69b7bc50ed126107cf3d2505d08a02b"),
    "tinybrain-full-flowr-s09": (655360, "d70dd06a64685fb74b6c6a20f5641229862cdaaf25f16f2e67399ecda7a9dd29"),
    "tinybrain-full-flowr-s10": (655360, "555ee8909bb893997481c1af00a8d938a32c67971e77eb609139f239e5322d38"),
    "tinybrain-full-flowr-s11": (655360, "1beceb309fb4bf1c474ca8b72cf61f72d201d2c969f9e6e3c5f00e2c0ac845bb"),
    "tinybrain-full-flowr-s12": (655360, "1ef3f084a301e605c14193a89a3f22222e35dcaa60b3f2571919621201cf1061"),
    "tinybrain-full-flowr-s15": (655360, "dfd6d67903d6f75cac7b3b9f28cd4d0363f2954f41fc758f527b894fc075f21c"),
    "tinybrain-full-flowr-s13": (655360, "5162416fbbead64d768f144d0fbe6514a459b601fcc647aa93d0d5c0d96cc4df"),
    "tinybrain-full-flowr-s14": (655360, "16638b16f0983c2fd838ca008d7353ca050e5681c70efecab4b72f8a460eba33"),
    "tinybrain-full-flowr-s16": (655360, "abcf7bdafaa3d6b8c9c1f15bb3c55e9afec622b8ec746e40e2335bce9ac43d4b"),
    "tinybrain-full-flowr-s17": (655360, "93d7254017a9e34ca2ce04eb39c41f37e12c38ed102b11f051336c6336e35ca5"),
    "tinybrain-full-flowr-s18": (655360, "94acd276c32b881452e1ca3fda20efe7255e469d2290e7d88f7f14e18f569af2"),
    "tinybrain-full-flowr-s19": (655360, "d384879e63fd1d5af895bd3e75dd45d3314832c1a181fd15d99de43850b6dc04"),
    "tinybrain-full-flowr-s20": (655360, "bf29c1b4b17fb0b77f5284a149f09081c3f4ab9f866115373053586b760d2b1e"),
    "tinybrain-full-flowr-s21": (655360, "4fc7bd226fe87b9a669a2856750e828d3e27f6e5a7fdbca9df73899bdc430a92"),
    "tinybrain-full-flowr-s23": (655360, "582f09ac33ee5e185268a22485ef272b7047b3d70aa66580e8ef3b2e72a342fa"),
    "tinybrain-full-flowr-s24": (655360, "8a507f65f94c56ebd70ae3b571240d4be681e550585a62eea86a703026055ad7"),
    "tinybrain-full-flow-c": (655360, "e634bec15b2fc126ceed10230d9e3fa7f0036a88dd6d780eac16a7203950d04e"),
    "tinybrain-full-flow-e": (655360, "4fd7f8e8cb6f764e7d294b96b70abfab9da3dc7d03de9cc2a8da45ddaef347b1"),
    "tinybrain-full-flow-f": (655360, "453c1717b3121dc7fd5c7d566133d3ba74df6b02910451b88d09a63df2b6146a"),
    "tinybrain-full-flow-g": (671744, "92dcc0a2b5ce0d1bff138554c92a40204844d4aea618270f180eeb2480cf9eaa"),
    "tinybrain-full-flow-h": (786432, "7271132cf13d8de3b93b0cfd7fa149538b00762edf30e5c9d13dba186c13bc21"),
    "tinybrain-full-flow-o": (671744, "917647b0d5d1af7f9e96ffe51a9c427a3470e09726a0d052c1099d9e9267a13a"),
    "tinybrain-full-flow-p": (671744, "069db2eb2573860e2292169337dc8536f824ad910140aae8ead4303d4d123ff6"),
    "tinybrain-full-flow-q": (671744, "0d6779340fa369a793e18724400a167c2cb1fcbddd516d2c944a05344b9834cc"),
    "tinybrain-full-flow-r": (770048, "f80a0d649f1778937d0eb98a50a8bdd2c7b93ee2dc8c99f352b27f0c88f1431d"),
    "tinybrain-full-flow-u": (671744, "59d1b8c38b159c871d1aa5fb2a07fdf3e67513973ab8d1511e1c12b1bcba11f5"),
    "tinybrain-full-flow-v": (786432, "e6ea0e143055c5771d80de7865eead6a2efa2fb3919347194dfca053512bb8f5"),
    "tinybrain-full-flow-s": (671744, "ccce92b7034bdc537ef5aa6227beab195b5c6424cba33a233a709fe79c0e6b77"),
    "tinybrain-full-flow-w": (770048, "fb5333c298f60ab4355cd4fd76c5ec98589d6f8d32db54ea4b941bbca4cdc7c7"),
    "tinybrain-full-flow-x": (671744, "2571c5af0bd9b68e64e7b0a553c322c23706b2139d5ae9d6c8561da85989c0c3"),
    "tinybrain-full-flow-y": (786432, "58f060a92485dfcc963617ea0218f882149b2d0c15084255d66bb73ef0fc69fa"),
    "tinybrain-full-flow-z": (786432, "eb13dc00345b0d5049ab5f104d8eeaa0eeab53f3a274f7d6beffb3c6b84294cf"),
    "tinybrain-full-flowz-s05": (786432, "ed43b01d73a7c6b7b4b712057c0c935e22022d6c46de56d7df35f4db80379c02"),
    "tinybrain-full-flowz-s01": (786432, "6d9c19dce02ca7f8523f9c7a6740f7e89be98773beba6928327aafc500aa31ef"),
    "tinybrain-full-flowz-s03": (786432, "d24f918ec6695ed18fb05b0f843e08e23742bacb76bf222179ca995395cdb2b7"),
    "tinybrain-full-flowz-s04": (786432, "7527734f41a0a915982fcd93da31e73bceea425bd91d2dee0654def8e5c8ed51"),
    "tinybrain-full-flowz-s02": (786432, "a8a334b1e50de86e11e28d6b46c4ee3593687022071fe5b37108c21e0127888f"),
    "tinybrain-full-flowz-s06": (786432, "b1ea80443ef18658a570e2fa9da6ff9d87e2fbf0a735be30711a43f78cc217fd"),
    "tinybrain-full-flowz-s07": (786432, "86e4577c72ff847771b518f4ad08119baf9b61d428e0c7cd8cc34c9ed17713e7"),
    "tinybrain-full-flowz-s08": (786432, "ae9ae352a448b3e1f7d816030157c858ae46d98f51b2169100a264ab393cad0e"),
    "tinybrain-full-flowz-s09": (786432, "bbeffa30438284e0df62aee158790b36ac525d4ed720563bc1f87adce2500da1"),
    "tinybrain-full-flow-aj": (786432, "7814068c9417b1634180157451a50fbf3625cba4218e18bbc3375a7247af06c4"),
    "tinybrain-full-flowz-s10": (786432, "491b9deed1c0990d2b0002835c3cf6cda1512ba617b6a6da036aed9b03694713"),
    "tinybrain-full-flowz-s11": (786432, "0d59cb48d9acdaa26fdbd45dd9ab0531991d16c419081d1b75422cd1c382e452"),
    "tinybrain-full-flowz-s12": (786432, "ef245e71d7204e1fdaa904c50ebac482c9ba4de04520727a18fbe2b5a6ad4d37"),
    "tinybrain-full-flowz-s13": (786432, "5d224af27021ccd07287604fe43b7b471a76cc2e33a4a2d8fbeccca15d05799e"),
    "tinybrain-full-flowz-s14": (786432, "aa4b7788efa165a5ec676969d5414a0ab0baa60f0ef4c0cc88fff29b368c5971"),
    "tinybrain-full-flowaj-s03": (786432, "2ddedee783bafbcf5426519535bd2a9e4ba96977f85298592916fff4cb81f154"),
    "tinybrain-full-flowaj-s01": (786432, "ff239db8efb152da6bbc49532c2bd1d66de91d0753deb47f19559672805a22ba"),
    "tinybrain-full-flowaj-s04": (786432, "eeb80ac491ce687f9b4d3bd5404c638d7ac0d88ae4babd80bcbd7459307d3818"),
    "tinybrain-full-flowaj-s02": (786432, "e583e021b389f4b77a5482a24bfeaccfd03f63156c7b918795fa90f7c29f800c"),
    "tinybrain-full-flowaj-s05": (786432, "513b03a4554e293445d2ea849511bbbf608dfffc6b855f0da1340514fb17113a"),
    "tinybrain-full-flowaj-s06": (786432, "86acc99eb74c125fa3c6eafc2ab27e3653d7caa4f9116c8bc203e8ac3638fa20"),
    "tinybrain-full-flowaj-s07": (786432, "7248398a1abd50311b6a55a16974318421d6a6ea7da7002899e40e32790c3ef6"),
    "tinybrain-full-flowaj-s08": (786432, "094778fe6261d5a3dfbaa85c9102b909e3a056c6321ad2cf92abd5408fbf12e1"),
    "tinybrain-full-flowaj-s09": (786432, "5f5164ceddb21e404b876a368bcb269b14c98b61bc9e6935827c2d9319aff366"),
    "tinybrain-full-flowaj-s10": (786432, "e942c0ddde02948e527def71311ad693c49e7915f83743793a247eac74a2cfe9"),
    "tinybrain-full-flowaj-s11": (786432, "8ed1ef0ad2fa7f0602369221b4a399f563d36885c05fdcd5c43de5cdc5464888"),
    "tinybrain-full-flowaj-s12": (786432, "922dcd398791565ab7eb961abebef743920ead15ba08857656bdb1a00bd37d3e"),
    "tinybrain-full-flowaj-s13": (786432, "751d0bdd907d1f813d50832d50941f8f7cdeb45e353151b456e2743cf9db5f6f"),
    "tinybrain-full-flowaj-s14": (786432, "b8e0e5df0ad614a97656527ac8b7774691961906b8d9e2eebc01909f162b81f7"),
    "tinybrain-full-flow-ak": (786432, "53fdc5ea4dc80870263d563a3c601673ab2d2fd25a2cd86b30b65265cb0b9b7e"),
    "tinybrain-full-flowaj-s15": (786432, "c6fddd99c335c57ee5a44777ea07b4b9a4d593825f49e3576c35c75c7668bd41"),
    "tinybrain-full-flowaj-s16": (786432, "210fd3d8b1c2a60e2888010fdb08d152ad1c57f1b990a399160d68120dbdd8db"),
    "tinybrain-full-flowaj-s17": (786432, "2452e4ccd368fc78ccce7d3167672b16592d2a3e4b8a78cf49fae56bb2d622a6"),
    "tinybrain-full-flowaj-s18": (786432, "fc1d96f0c3850cb3793ac57623561e781589f65a7bc05fd80f37988b3a30872b"),
    "tinybrain-full-flowaj-s19": (786432, "46a9929deb35014811e9e5ef853610a0c0b39bd75a30db87ceb1b4c9ab0b3da2"),
    "tinybrain-full-flowaj-s20": (786432, "4c9fa2ccfacee8030c65e56e3e8122a8d14e19a1a820a31c13538d91eeaef191"),
    "tinybrain-full-flowaj-s21": (786432, "0bf218b7780daa23f82f3347ba14a8c01a9fd056d3a6100bb347207d18ebea5e"),
    "tinybrain-full-flowaj-s22": (786432, "b2cf3a9f5c7a393ee8b471cfcc587f869842794d8a8698245fd09b5a672fd8f8"),
    "tinybrain-full-flowaj-s23": (786432, "42b9b2f28cc66570542ed080de859a576ea02c47b92638a530dda2fa712a8a73"),
    "tinybrain-full-flowaj-s24": (786432, "d525f3dd983778dd7ff5fccc6cfe775d5bd04f8dd294e2470007eeb6bf9b0797"),
    "tinybrain-full-flowak-s07": (786432, "69dfbd8ef97ae8578551f53b9e1323a1225333fc616fb3e3347dfa469c2120fa"),
    "tinybrain-full-flowak-s21": (786432, "5d326526196ff1450b9af99f525da80b0b450d71826025c7135041045d751de5"),
    "tinybrain-full-flow-al": (786432, "9c6899e671558f1d27e6913faee666a85ab9a8979c57764f22b842f5e9c44dd2"),
    "tinybrain-full-flow-am": (786432, "7f76409b8a771cd565735c4cc844570555113b8a4602bdfa71976fb222f6ee42"),
    "tinybrain-full-flow-an": (786432, "62e8547785ac2653563736c0f4106be85579d3dbfeab5a5fc33fca4653561c95"),
    "tinybrain-full-flow-ao": (786432, "d1989e5bd43f7da0868cda0e0d29090f6414903915d6aa6b490272286753d1de"),
    "tinybrain-full-flow-t": (786432, "4ec5e8f6443bfb8fb32977ef2b7388448280c245c20fd005fd54bf819dd96d0a"),
    "tinybrain-full-flowan-s21": (802816, "21f6c4c5a6284a3bb9cbf4e36d4bc303ea636422af97860d4a8a1b04e9adec49"),
    "tinybrain-full-flowz-s15": (786432, "4d4745b522bb8919fc5a86c8fadb90f794ac1c46e2320577893532a2b61b93bc"),
    "tinybrain-full-flowz-s16": (786432, "241f4289559908030188978037a905bc26270fd75fd3cc81d83088c35346d99d"),
    "tinybrain-full-flowz-s17": (786432, "3d25b203a4de4db14ded599cabbb070bf13ff9fa162858729102b8fb742c2cbc"),
    "tinybrain-full-flowz-s18": (786432, "eeaf262cf77c67cd584f4179e4adf60d44c7badef1c1396bf7bb465f27142f3d"),
    "tinybrain-full-flowz-s19": (786432, "ef4e5fcf2b203c07719c4cd114e23adf812832b360855605ed79d12641313c7b"),
    "tinybrain-full-flowz-s20": (786432, "76aa18f4b1686cbc22a07c037d1d1fc1755e3b5dc02e360c52306448477e0843"),
    "tinybrain-full-flowz-s21": (786432, "e8e29abaae52ef20a11d6fe7271e6714c95db91ef3078935f5aa45d4a7ac6da8"),
    "tinybrain-full-flowz-s22": (786432, "dd9a73f1c5fcd07f421e8f632e6d2f9632d226a08808718e62b46b392046bacc"),
    "tinybrain-full-flowz-s23": (786432, "f22613a8cfb1973d195ba7370a9ff8dd15ad83e32b2182b4715ac1d0628f99f4"),
    "tinybrain-full-flowz-s24": (786432, "1fd3318f9bc3ea01b18d026e456bf66bce26df0d9a6decb305f901ff9121a601"),
    "tinybrain-full-flow-ap": (786432, "d4f36b833a53a3397ed77c0ad959162df6427e787abe95bd9542eace70182324"),
    "tinybrain-full-flow-aq": (786432, "62e8547785ac2653563736c0f4106be85579d3dbfeab5a5fc33fca4653561c95"),
    "tinybrain-full-ax-c1": (786432, "f1de08433543456a608bbfdb904ef3dc7d6fcba8cc5f5745227ad958168b260f"),
    "tinybrain-full-flowan-s01": (802816, "6ee1ab68484c2fc907c45ca7e05ef66dd1340f1c36b46a7f572b05c27c9d6996"),
    "tinybrain-full-flowan-s02": (802816, "e36129b334e7544c1c75b1c7754939fbcbd7644d81d92baaaa7f78f83b3863f1"),
    "tinybrain-full-flowan-s03": (802816, "40d7cf1ab63c425f97b299d27c7353aaa4b4e610a13339c7c305b140142a9318"),
    "tinybrain-full-flowan-s04": (802816, "20a4a7dc93a19df131d19d0e88268628a98a8b5d43a039cf60513f79b32ffd09"),
    "tinybrain-full-flowan-s05": (802816, "003666729eb01c8c08de3c28d7aa88ab47ab19a10e6e13bac341647cedf8a529"),
    "tinybrain-full-flowan-s06": (802816, "22f7d57e60b38427e0184461c56572ae89a9c50eb5bb52f89ec9b4845c7e568b"),
    "tinybrain-full-flowan-s07": (802816, "82a2b2f14e6d10e234c61f5784477fc03a3f126cb24b634516692ab332d00a28"),
    "tinybrain-full-flowan-s08": (802816, "1dc7ba7feb6edce23b0e21621297f652264aa95d436ba0e1f28b71790d26010e"),
    "tinybrain-full-flowan-s09": (802816, "7261348bff41615ed4e50e6f20be068c392ccc6cf0ead652f3c2bc04b9d2d6fa"),
    "tinybrain-full-flowan-s10": (802816, "31b3102d8786dbb7e39ec70fc3c9e104cb6a2bd2180a0a3fa24d5a51f1c60ebb"),
    "tinybrain-full-flowan-s11": (802816, "c5e887d5f03f40dabcf6189b455dbbaf15d2f4a5b7a6f7b20d8434a440189271"),
    "tinybrain-full-flowan-s12": (802816, "043b71c9b9c5b3b58b28732975a2a823d4ed9ac664d6b06328f9987085959f5c"),
    "tinybrain-full-ax-u2": (802816, "64c8211969d51433f1ebfe6a5ae7a42810b7083f2b637f59b2c63a3dff4c97b4"),
    "tinybrain-full-flowan-s13": (802816, "87288877ac9eb9fd2c4a75041fef71acc06c6ca26bf51524cf459e423688babc"),
    "tinybrain-full-flowan-s14": (802816, "046fd20ed378df9a122352076945ba1fe6a922caf4c158fd915358ef13d875fb"),
    "tinybrain-full-flowan-s15": (802816, "4ad72eaab8502ca9896ab3c71b1b0d1d2bbec8bace5e0b3a5f5e4ad6b2418369"),
    "tinybrain-full-b2-a14": (802816, "a915df8244224aa5bccc0ef9fe08542b70df12cb4db9da48d96dcc2e2436037d"),
    "tinybrain-full-b2-a22": (802816, "7d70d9f75781c2fe25dd1412a01a5b68a9406cc1cb2de724896e430bf688bb4e"),
    "tinybrain-full-b2-a35": (802816, "0226a67cfe77f2c93c1757e5466ddd7fc9c1234635eadcc796c40f4e21526884"),
    "tinybrain-full-b2-b14": (802816, "7f9800246afce84393293fd649bf2628fee2765522e48fc20a5e699c3a4b76ec"),
    "tinybrain-full-b2-b35": (802816, "40760feb74ebcb23155f92af6cf818d523e77fe0f019516d77826c6b1a9b6660"),
    "tinybrain-full-flowan-s16": (802816, "018aeebe5c72f3473a1f6fd99fec9a2cf1e9ccb425c51edc67f4f791723ca85d"),
    "tinybrain-full-flowan-s17": (802816, "53a42c684956344cfb74b2963db9fb0851593b638bd4604613ff2ac3d7b17d4a"),
    "tinybrain-full-flowan-s19": (802816, "df89d3058788e95b8e112d38112735f72e612f3505d4c091858fa60bf8cec771"),
    "tinybrain-full-flowan-s18": (802816, "73714bfa774236a3cedec468cba65623953de2c6addd47992ef0b4f7bb64c09a"),
    "tinybrain-full-flowan-s20": (802816, "b5cdf97a2a7b94d53a3d58c12f044486905414f8243f2fee7b1c3bb494b694f2"),
    "tinybrain-full-flowao-s21": (786432, "41359ebad9f1bae205436f1fbb0795b60a6eaab7f8e8e2fca991546df3fea1e8"),
    "tinybrain-full-ax-p3": (786432, "f41ee656157ea674bce777cebb53f06961880fdbc70f9beb5122952b17c28cde"),
    "tinybrain-full-ax-p4": (786432, "ca250672fc2bdde4f0da576ed43796cf6f6811383e854ad8364208390a2fe7fd"),
    "tinybrain-full-flowan-s23": (802816, "5781bb73d52cf82821e9d40396ebb3d0881ebb2ed9ad42b34cbb170c13e5d202"),
    "tinybrain-full-flowan-s24": (802816, "073b32218af98a44e0b2a4a5d01b6f7b8d0797c1ade1f5f08046777aa30594b0"),
    "tinybrain-full-flowao-s03": (786432, "4f6bd2f3b943fb341b0c2066c74a07552b07f292e68f53a4031d7dd9f4ec2f1d"),
    "tinybrain-full-flowan-s22": (802816, "d19923397bf76cac89de60ad1f98da214f849706cd43cae2651743e5304b7d55"),
    "tinybrain-full-flowao-s01": (786432, "ec4bfc5cf17b82b76bda03f96f70b3311d651c38219b2b5a1a6bb8339285100c"),
    "tinybrain-full-ax-f1": (786432, "ecc09dd08040ae94a6d05d7a49af862e594d6ec97292985522ae25a92c79cf8c"),
    "tinybrain-full-flowao-s02": (786432, "4bd13355337424b1dcc92c4c32058c6d3d28a2b370b441cb45722a69cc3a510f"),
    "tinybrain-full-ax-l1": (786432, "77094c453bf9153f0d6c859e646fed75e5a7113aa61d1f3a1be805da80c92529"),
    "tinybrain-full-ax-y22": (802816, "b86c3acb52389a1a5cd472434a82bd2964926587785cc1bd1a8307116fb3169f"),
    "tinybrain-full-ax-y14": (802816, "ee77fb6751c1f9e186f45e31b917da018ad15e424f6da9e471d967d2aff19904"),
    "tinybrain-full-flowan-b08": (802816, "ead460792ca1483b8b40a771680e7bcb3a8d4eb9f7781c87762e92b9a6d6b545"),
    "tinybrain-full-ax-y35": (802816, "22d0742df56892220671865d71d91e8d00f0bb20bf21a6f632c8cda550d0d589"),
    "tinybrain-full-flowan-b12": (802816, "75ebad8aeb72c4fc587e071576791a75dbed2ffa390789d4c6f6a5106fe021fe"),
    "tinybrain-full-flowan-b16": (802816, "1da499fab969d96a884565389bb2a7578935a93ea79511a29b58fe25aa3a42ec"),
    "tinybrain-full-flowan-b04": (802816, "dec7b2a02bc93ebcd87317415be51b0bbce26e2db95652e4f6d23962486895f0"),
    "tinybrain-full-flowan-b20": (802816, "047544b5030077eadcaa548e373be7a8a1770fd43a3cbd6ed7425e7ad9475c27"),
    "tinybrain-full-flowan-b28": (802816, "4321b740575d04cc8fd91882bd262f2cc630adcec69c269aa29387fac8e7484b"),
    "tinybrain-full-flowan-b36": (802816, "76f0d4a863f97e9a48f2baea48e5d587e807f876bb89416036f0ab593bab0774"),
    "tinybrain-full-ax-p5": (802816, "332e4bb4b47e4d5a9c6dd9b0af4deae26ee31e785a5151569f66dd056c8b550e"),
    "tinybrain-full-ax-v1-s02": (802816, "bc82317fa6bd01f5d129a1361d79c5d49bf06303063969628b9aabcf3dc542cc"),
    "tinybrain-full-ax-pv-s05": (802816, "481cde0d35492027980277f415ff3b4936303761029507c9025925f81d3fda35"),
    "tinybrain-full-ax-v1-s05": (802816, "2b42f38cd2b44333c832d3ae9f242b4f41cf11398a726e978e2cbc4cf0d7b055"),
    "tinybrain-full-flowan-b44": (802816, "213598aa6bad59ea116e54bdfbd7dd53b3fc16ac506133f064d8fdd90c0ad1d1"),
    "tinybrain-full-flowan-b52": (802816, "84e15cee89e35d3789b143e386e73330313410c6d95eb98118001e7558685792"),
    "tinybrain-full-flowan-b56": (802816, "54490881021d0788b3b52d2859463c697bc3d962bd4488e4b2f59c039fd65aeb"),
    "tinybrain-full-flowan-b01": (802816, "6b82c4019aa1f10894c32e6ecf3059a7d56a4a29a38fc8e9c9bde580b9efa62b"),
    "tinybrain-full-ax-f2": (786432, "01d1c9ac0950cd8d47a8dfaab79e33a98bb74e9205547ef30e9994c870a9ab52"),
    "tinybrain-full-ax-q5": (786432, "c8637d689cc3249a9eaad8c8c6bc624a2b47c671338a2b52b799ffacc82ab4b7"),
    "tinybrain-full-ax-m5": (802816, "121fde0ac8f79600632a540bb761070ba86e555c22b8ef8858d2f692b06def04"),
    "tinybrain-full-ax-m4": (802816, "1be262a364ab80a7b7e7eafbfb8f386dbb3e9f2d246a6fd34e7b7c8184eaae8a"),
    "tinybrain-full-ax-sl5": (786432, "f838825fdc31bd00dc313869f173c3955d5f46683262d616e78fc00cd08e33ff"),
    "tinybrain-full-ax-m5-b04": (802816, "bf3e5718096d687dd14e2380e75264efac52910603081f56985c08f405b0d65e"),
    "tinybrain-full-ax-m5-b08": (802816, "115727558056a4f7d9cf9bcfab9be2ce87c1eb78fb66268de827c672bb4d7127"),
    "tinybrain-full-ax-m5-b12": (802816, "aced14778d95c6d9d58d7a608a76c16aee3c944be9e4148c5a295c42d74ba0be"),
    "tinybrain-full-ax-m5-b16": (802816, "640cdb479d92872e5afdac61f3bd0b00cd346fb342101b49e42fc68d99f0737a"),
    "tinybrain-full-ax-m5-b20": (802816, "d0ee4151f43c1b1e26a090c923669e4ac837faff9dbbcc7f7d6f2b6a9b458628"),
    "tinybrain-full-ax-m5-b28": (802816, "16abb3869f5873f8787aeb1712bd87a43748344eefe89b07021b2931a305bac2"),
    "tinybrain-full-ax-m5-b36": (802816, "d92e269cb3a686b4b848b9496840362f3461b01d11a2a6eacf671ea0a705a978"),
    "tinybrain-full-ax-rpt4": (802816, "37703a19112e7fde632ae321898634f5eb59b752bf8880f444e7a6e4f7aca27e"),
    "tinybrain-full-ax-n1": (802816, "6e589cf8b81cd854958bf593f771b8ceaa9de106867a569b35a595d7b15be0ef"),
    "tinybrain-full-ax-m5-b44": (802816, "04ea280117ac01a4ef99fb22c3ae89145bb21d897f3647dfba0c5fd95bb85a9f"),
    "tinybrain-full-ax-m5-b52": (802816, "97424fc5de420942e09114a875275dd3623a0f0c42facd36605edf394fe20b79"),
    "tinybrain-full-ax-m5-b56": (802816, "1fcebb9477d722e73752c95e92aa846152bd80a489925a886ab30cfdfc9fe7a6"),
    "tinybrain-full-ax-m5-b01": (802816, "ef6bcebcc38f0b422c1c35c5b416575cdb030d4afe22e038f549dce4a579946a"),
    "tinybrain-full-ax-n2": (802816, "6f7d85b5267739585a7984ae57c1ed96b3564b767773fb35815a213b1692ce1e"),
    "tinybrain-full-ax-n3": (802816, "1c9d0c97ef194421d2c98da3157fb0c2ff8842d478b4072149c7d25966cafed5"),
    "tinybrain-full-ax-n4": (802816, "c4d6281eabbcb6c7dd2fa09833820ab3a20e00464dfa5fe51fb6f31a09e23655"),
    "tinybrain-full-ax-nu4": (802816, "80ab045eec8f65c46944b0502529f2d8f97a1b77b1e9936bfc81bddd0802a454"),
    "tinybrain-full-ax-n5": (802816, "b3aaf80a3f621c1145c2958a074e9716c47e4ac2d07bfe8d2006cb31a22f1671"),
    "tinybrain-full-ax-nu5": (802816, "68aaf1cb9f04593a46baef6f79805908f1806ca1eac6d06e3379313de34984df"),
    "tinybrain-full-ax-n6": (802816, "6a85e69dca0a213488e01c957fe73d4cbd29d9eebbba976063ee7be14051256b"),
    "tinybrain-full-ax-nu6": (802816, "b8327bf58ba7734635c2b572ba019ba536926ba0aabf3bf9abc3025ddea20589"),
    "tinybrain-full-ax-npad1408": (802816, "748cced01139ab438cb58873a46013eafe74a9d7cf4e170962f67f2ab573bdec"),
    "tinybrain-full-ax-nupad1408": (802816, "c1f0740356a580d38342f0fe86ba893269880779ccc9a70f86e8a46964493208"),
    "tinybrain-full-ax-lat18": (802816, "98148e9a6239f24b71dc5d8025ab94929f4b0b131d1596779ffbc07421fe6121"),
    "tinybrain-full-ax-bound18": (802816, "76b4ae70bb40da33e42e580a0a680ee44c8b8fb04e062074a19620d8d01eaad0"),
    "tinybrain-full-ax-fast-b08": (802816, "ea8c55855568f4ef763dc8d115ee0339d985be40c21624e1a48aedf3af3e5fb1"),
    "tinybrain-full-ax-fast-b16": (802816, "ce09d42639e8ad50db9e1dc867c75da6291c55d97671acb51803e4652bcf86fb"),
    "tinybrain-full-ax-fast-b12": (802816, "44452792dfbb7ed21c3f6e2bdd43f4790874f135f6b5414aa32e05b0e036ee7c"),
    "tinybrain-full-ax-fast-b04": (802816, "55cfa2245d65ec520471dca82cb3085a11feb30f7bbaf2098b446b6232c30016"),
    "tinybrain-full-ax-first960": (802816, "eee7dee132ea94f6f3e23d4f577cbe61bda3c796eb743559636e096d0c25dc8f"),
    "tinybrain-full-ax-fast-b28": (802816, "254ca0d529229dc2430d21eb69bb0013ff21c1263488eca843240be0752ec294"),
    "tinybrain-full-ax-fast-b20": (802816, "1344921852aaf2fcc3f266302cf898f27fdc152c71db373193911f038805dd85"),
    "tinybrain-full-ax-fast-b36": (802816, "37cf205eeffd70afb82341dedf1251889a668ef92aa44dc779308a201ff3d446"),
    "tinybrain-full-ax-fast-b44": (802816, "63cc8b70ce75d68bb5bda609c5d947368f7e72187f2ae573922dd72543b7c6b4"),
    "tinybrain-full-ax-post448": (802816, "1d28ce6638384c181feca40afa345a7b3009cc4171b4e9877fb63283d856e994"),
    "tinybrain-full-ax-fast-b52": (802816, "7b7f13b833edfb24cd48cc93095dbf29057fbce092131a5de0f19504b97bcd08"),
    "tinybrain-full-ax-fast-b56": (802816, "2668817f4a0a1d9dce61195bee0bf22437678f5beb92913d3e9615ae243bd7a9"),
    "tinybrain-full-ax-fast-b01": (802816, "71f1014082289638f8867669f353f540ce92aa188296d1c197814d96cf924529"),
    "tinybrain-full-ax-gpx1184": (802816, "ec96ab8f2567f33fc05ac9e6efa80ce0502d148526ee04c28da1d1f5dc7d983f"),
    "tinybrain-full-ax-line-b08": (802816, "cfbfe0dc0c17f255ee8d59ca3e7658a0e933cc3a1598540aabbaa468e6ac59f3"),
    "tinybrain-full-ax-line-b16": (802816, "2649341c573f11c04fed3e6198be3885133db4e22cdee1efe5be359d99f08769"),
    "tinybrain-full-ax-line-b12": (802816, "bade3a4cb061bf77c867226b9dae3976dfc2ad063f51366031154a9102743626"),
    "tinybrain-full-ax-line-b04": (802816, "3d1313cb49c1f463b87e96b8ff6db5f91eb379b249589988c6437a175639ad2d"),
    "tinybrain-full-ax-line-b28": (802816, "761f49441f892fe260a1a9ee5de73de6c6497f4c8fec70067fccb2034f867466"),
    "tinybrain-full-ax-line-b20": (802816, "61db1eb7a4d41dcd4394959f514d828db0e92e6f8aca33262bad3808bc9adbe2"),
    "tinybrain-full-ax-line-b36": (802816, "6d61e9d7251684623383dcd41db370c96a6fe9a9159c9a6be7d3839242c23425"),
    "tinybrain-full-ax-line-b44": (802816, "295a9b448be043d98ecd437abc55df91a6aa0ff8cbabd9e39fcca7e0ea8aa95a"),
    "tinybrain-full-ax-line-b52": (802816, "16e26ef85f0ffdfb51681350c3f3184fd31c819210762d4879f80ea229f85e9b"),
    "tinybrain-full-ax-line-b01": (802816, "deee0e66fba4f53d143805a583ae00610a62bdac32c487e04323f77e886efcf7"),
    "tinybrain-full-ax-line-b56": (802816, "3bab4f360e90326a136f058fd6bbdfdf08ebcfc54425b6ed6e4728a99a9a8097"),
    "tinybrain-full-ax-gf133r6-cold": (786432, "661d06614def621bca0c6c46128811efa44dbe69e1f25e0690d999fca55f9f07"),
    "tinybrain-full-ax-gf133r6-filled": (786432, "661d06614def621bca0c6c46128811efa44dbe69e1f25e0690d999fca55f9f07"),
    "tinybrain-full-ax-gf133r8-cold": (802816, "4f834ef8fe11fe8694770fc17c7fb05abb00192d6e5340c9983287df865eedf3"),
    "tinybrain-full-ax-gf133r8-filled": (802816, "4f834ef8fe11fe8694770fc17c7fb05abb00192d6e5340c9983287df865eedf3"),
    "tinybrain-full-ax-edge4": (819200, "ff10b8c422102536174ec4be55b2d989533e1a3dee0bcf5c27cd03d398f381f2"),
    "tinybrain-full-ax-edge4-empty": (819200, "643a338c5aef8253d7a6f4e107d5667eb5486067a0bfe72085b440d147dee06c"),
    "tinybrain-full-ax-edge5": (819200, "06dd75e7e0eb567a19dae223dd08be8d8ea2bc7501aac4743e92b8151291011f"),
    "tinybrain-full-ax-edge5-empty": (819200, "720bce8cea340bc71e4a880f363bee380caae499e2bea4f0b4661a1e4778daaf"),
    "tinybrain-full-ax-qhome2": (802816, "008b5282c9f27cd05d929b2aff1ffff3b94125fe99faf1ee64ee2ba6707bc670"),
    "tinybrain-full-ax-q4exp1": (802816, "b88071cbb9fbe8b43d8e445bb652f66562b321895c448650d102abf0cb28fe73"),
    "tinybrain-full-ax-attg2": (802816, "149ace771afcab15c193bfe50ffb0c0be7128130f991978741a5cc107d15aa54"),
    "tinybrain-full-ax-order-joint5-cold": (802816, "0384cbce860bc7a70fd5098ca4c63cd5e3fd0764f9db2f84ca48b00b89bbe60e"),
    "tinybrain-full-ax-order-joint5-filled": (802816, "0384cbce860bc7a70fd5098ca4c63cd5e3fd0764f9db2f84ca48b00b89bbe60e"),
    "tinybrain-full-ax-rstage1": (802816, "27afcb27e0073af7fbd81bb26e7dfef77677ccd8f3c6197e1a4cd69292e64ad7"),
    "tinybrain-full-ax-qpready1": (802816, "507bbb1940c36f229127803ecaeab3875fb9c041591dfc4aa47c34f32d2c6966"),
    "tinybrain-full-ax-rstage-fine1": (802816, "ad44239d5d4da7afda18f35c437b7d7b3fb272904472eef8931b770c445f5d0f"),
    "tinybrain-full-ax-q4exp-pad1": (802816, "b7229e654a570238da13cfd6f7fef24a0537411395f1bdd3ee5cbbd82f13323f"),
    "tinybrain-full-ax-edge6": (819200, "9d0c638a5ff06972c3d5a8f65ce48f448d960bc26385e4e79aeddd9c556670e0"),
    "tinybrain-full-ax-edge6-empty": (819200, "7e6b5e8be0af5e13e8908a99641453cf11f20897d4c181ef1f27effb585df37c"),
    "tinybrain-full-ax-gf-first12-cold": (802816, "96d0585041410c575ca6829a0c2fcab60a4671ecb7f8920a847f18e083cd2778"),
    "tinybrain-full-ax-gf-first12-filled": (802816, "96d0585041410c575ca6829a0c2fcab60a4671ecb7f8920a847f18e083cd2778"),
    "tinybrain-full-ax-comboa-joint2-filled": (802816, "dbf3f0618dc8f752e831daaf2e7395a6c1bcc5e5ebe34e55e440eebe68047875"),
    "tinybrain-full-ax-comboa-joint2-cold": (802816, "dbf3f0618dc8f752e831daaf2e7395a6c1bcc5e5ebe34e55e440eebe68047875"),
    "tinybrain-full-ax-comboa-map1-filled": (802816, "947a73f2fc8cdd12ce93c268e9e0d622dc186dfbd32384336dd6b1147f525697"),
    "tinybrain-full-ax-a133first-ord1-cold": (802816, "988b2188bb13bd23836780caa513237e7cb9bdeffb0ac50ae4c0d900d73621a5"),
    "tinybrain-full-ax-a133first-ord1-filled": (802816, "988b2188bb13bd23836780caa513237e7cb9bdeffb0ac50ae4c0d900d73621a5"),
    "tinybrain-full-ax-a133full-ord1-cold": (802816, "ecff36f8e5e50db8e19ffa3b288b9cd81852b188ecc575526b16f14557695182"),
    "tinybrain-full-ax-a133full-ord1-filled": (802816, "ecff36f8e5e50db8e19ffa3b288b9cd81852b188ecc575526b16f14557695182"),
    "tinybrain-full-ax-afix-ord2-filled": (802816, "c5f41cdba9a4a5d68e237b773ea1662bb8b525a23b4fc0f081f4158fe52b3b10"),
    "tinybrain-full-ax-afix-ord2-cold": (802816, "c5f41cdba9a4a5d68e237b773ea1662bb8b525a23b4fc0f081f4158fe52b3b10"),
    "tinybrain-full-ax-afix-match1-filled": (802816, "510706b61cfd83606890c5bfa59e0caa6d23d8aa69f3c6cafede3f69ce3f771b"),
    "tinybrain-full-ax-afix-match1-cold": (802816, "510706b61cfd83606890c5bfa59e0caa6d23d8aa69f3c6cafede3f69ce3f771b"),
    "tinybrain-full-ax-a183ctl-100-filled": (802816, "69c9a7eb2d7eacbeeacc5d0f1e587bd6286dbd2f945b364e1aba26b0d88dd875"),
    "tinybrain-full-ax-a183ctl-100-cold": (802816, "69c9a7eb2d7eacbeeacc5d0f1e587bd6286dbd2f945b364e1aba26b0d88dd875"),
    "tinybrain-full-ax-a183ctl-133-filled": (802816, "5bfea325cd3350eae6883666dea9ab2663ddbb14df4ccf61e5022a099701109e"),
    "tinybrain-full-ax-a183ctl-133-cold": (802816, "5bfea325cd3350eae6883666dea9ab2663ddbb14df4ccf61e5022a099701109e"),
    "tinybrain-full-ax-a133trim-match1-filled": (802816, "ed8040a51a57c136f8577aca49d407b056d35aed589818138cc8d625788930e2"),
    "tinybrain-full-ax-a133trim-match1-cold": (802816, "ed8040a51a57c136f8577aca49d407b056d35aed589818138cc8d625788930e2"),
    "tinybrain-full-ax-ajoin-match2-filled": (802816, "f6d566ff98fefac3cdbb8a32caa1cb51f981f67489e34dc0ec024b1ab8d1aa51"),
    "tinybrain-full-ax-b133-joint1-filled": (802816, "a9c633eec7ec9e0752ed31c7aa0b0b7af040f4392ac4d1b6d838774789865d1d"),
    "tinybrain-full-ax-b133-joint1-cold": (802816, "a9c633eec7ec9e0752ed31c7aa0b0b7af040f4392ac4d1b6d838774789865d1d"),
    "tinybrain-full-ax-q133lean-map3-cold": (819200, "ddf602a151f527a9af0ccc8625c90c284c80717b2db8c617fc1217c70d92c0eb"),
    "tinybrain-full-ax-q133lean-map3-filled": (819200, "ddf602a151f527a9af0ccc8625c90c284c80717b2db8c617fc1217c70d92c0eb"),
    "tinybrain-full-ax-q133lean-p2-cold": (819200, "23491b8261bf70338be05db76442abae2ca8f75e461ea551c9a0296f5a100022"),
    "tinybrain-full-ax-q133lean-p2-filled": (819200, "23491b8261bf70338be05db76442abae2ca8f75e461ea551c9a0296f5a100022"),
    "tinybrain-full-ax-q133min-a1-cold": (802816, "63ba1da6bb1d34b2e7724cae2f7835aa87c65798ceecaa18844be7e3b6ffd306"),
    "tinybrain-full-ax-q133min-a1-filled": (802816, "63ba1da6bb1d34b2e7724cae2f7835aa87c65798ceecaa18844be7e3b6ffd306"),
    "tinybrain-full-ax-q133early-a1-cold": (802816, "872627548bf7c81d5a9ff1747d1a08689ac06d2972c954a8b2c5d670e41d4878"),
    "tinybrain-full-ax-q133early-a1-filled": (802816, "872627548bf7c81d5a9ff1747d1a08689ac06d2972c954a8b2c5d670e41d4878"),
    "tinybrain-full-ax-q133prompt-control": (802816, "ef8a4c457acc9b3701ee4a537bfeb6bc3c15133b4b7356ae8b87d66a7cddd04b"),
    "tinybrain-full-ax-q133prompt-runtime2": (802816, "4ebdecab86e2c413a86899d46fcd2084e59218acfda29618f3eed68fe994fa1f"),
    "tinybrain-full-ax-q133early-q6claim2-cold": (802816, "0261cf092a9193b3a63c5fffbd2a3c26d165d91dfe901123ab87349b402f8cd6"),
    "tinybrain-full-ax-q133early-q6claim2-filled": (802816, "0261cf092a9193b3a63c5fffbd2a3c26d165d91dfe901123ab87349b402f8cd6"),
    "tinybrain-full-ax-q133early-q6claim3-cold": (802816, "557c9a0bca49c8b2044c40acd7d0a77bd65ea9fd4df7c7c7f7bf9c13498f3b67"),
    "tinybrain-full-ax-q133early-q6claim3-filled": (802816, "557c9a0bca49c8b2044c40acd7d0a77bd65ea9fd4df7c7c7f7bf9c13498f3b67"),
    "tinybrain-full-ax-q133early-q6claim3speed-cold": (802816, "a41a97d16c64d8dcc21ef0c42fb8d9e7ac6f57bd79237b8064e7da4e07e80830"),
    "tinybrain-full-ax-q133early-q6claim3speed-filled": (802816, "a41a97d16c64d8dcc21ef0c42fb8d9e7ac6f57bd79237b8064e7da4e07e80830"),
    "tinybrain-full-ax-q133early-q6claim3trace3-filled": (802816, "c697b1c00a7e529f4bced073f4fda8b733cab31c618b40eb43f567b4aa85fd53"),
    "tinybrain-full-ax-q133idlehead4-cold": (802816, "6ba6b2d3b24eff7016bf54f8a957bed81fae44db0e6965b85d0df423f839b7a5"),
    "tinybrain-full-ax-q133idlehead4-filled": (802816, "6ba6b2d3b24eff7016bf54f8a957bed81fae44db0e6965b85d0df423f839b7a5"),
    "tinybrain-full-ax-q133q6peak2-cold": (802816, "00afd892024015884c101de6ad644e0097e59b0aaa7339c7f70c71954b7f386f"),
    "tinybrain-full-ax-q133q6peak2-filled": (802816, "00afd892024015884c101de6ad644e0097e59b0aaa7339c7f70c71954b7f386f"),
    "tinybrain-full-ax-runtime2-length11-cold": (802816, "4ebdecab86e2c413a86899d46fcd2084e59218acfda29618f3eed68fe994fa1f"),
    "tinybrain-full-ax-runtime2-length27-cold": (802816, "4ebdecab86e2c413a86899d46fcd2084e59218acfda29618f3eed68fe994fa1f"),
    "tinybrain-full-ax-runtime2-length36-cold": (802816, "4ebdecab86e2c413a86899d46fcd2084e59218acfda29618f3eed68fe994fa1f"),
    "tinybrain-full-ax-q133q6peak3-filled": (802816, "713ea86a8817de3b1aa720aedaa532580b4d23ad1d2b6d137d877fdff2b3b261"),
    "tinybrain-full-ax-q133q6peak3-cold": (802816, "713ea86a8817de3b1aa720aedaa532580b4d23ad1d2b6d137d877fdff2b3b261"),
    "tinybrain-full-ax-q133head6b-cold": (802816, "cb098671cc2cd731ef6351cdb843cd195ce525dd9d1b44eb6ab5cd15ec84811a"),
    "tinybrain-full-ax-q133head6b-filled": (802816, "cb098671cc2cd731ef6351cdb843cd195ce525dd9d1b44eb6ab5cd15ec84811a"),
    "tinybrain-full-ax-q133head6-runtime2-length11-cold": (802816, "797e84351107c74d9e4334338bd77c4f44e6aaa10528025a0e6dd73160c24907"),
    "tinybrain-full-ax-runtime2-length8-cold": (802816, "4ebdecab86e2c413a86899d46fcd2084e59218acfda29618f3eed68fe994fa1f"),
    "tinybrain-full-ax-q133reuse-runtime3-ax11": (802816, "432e6e66f243715e64f05a82e808dd75295ff52a115b8ea14001c4bf6f9af04e"),
    "tinybrain-full-ax-q133reuse-runtime3-ax22": (802816, "432e6e66f243715e64f05a82e808dd75295ff52a115b8ea14001c4bf6f9af04e"),
    "tinybrain-full-ax-q133-runtime3-control-ax11": (802816, "05c0dd7a02fb87a40413c9401200f779d058faf092725a75efac55f4bca5b2b3"),
    "tinybrain-full-ax-q133-runtime3-control-ax22": (802816, "05c0dd7a02fb87a40413c9401200f779d058faf092725a75efac55f4bca5b2b3"),
    "tinybrain-full-pause-peak3-filled22": (802816, "713ea86a8817de3b1aa720aedaa532580b4d23ad1d2b6d137d877fdff2b3b261"),
    "tinybrain-full-ax-q133peak3-routers-cold": (802816, "bafc0b5692ed61098f044c2a3545f70df01400f0b60a20f8d829544d3835dad9"),
    "tinybrain-full-ax-q133peak3-routers-filled": (802816, "bafc0b5692ed61098f044c2a3545f70df01400f0b60a20f8d829544d3835dad9"),
    "tinybrain-full-ax-q133peak3-relaxed-cold": (802816, "1be7cc9f2eb74708538750b8d6364b1aafac2be307db8e944289f2d778e0eec6"),
    "tinybrain-full-ax-q133peak3-relaxed-filled": (802816, "1be7cc9f2eb74708538750b8d6364b1aafac2be307db8e944289f2d778e0eec6"),
    "tinybrain-full-ax-q133peak3-card-a-loops-cold": (802816, "52e8d612b94b29b0ff6a2eeaa0f2eb073fb61dd9396f848dad06027e84360dab"),
    "tinybrain-full-ax-q133peak3-card-a-loops-filled": (802816, "52e8d612b94b29b0ff6a2eeaa0f2eb073fb61dd9396f848dad06027e84360dab"),
    "tinybrain-full-ax-q133peak3-card-ab10-cold": (802816, "c251d317254fd6bbd2f70c7d1c4773268495ac1718f5009698937a543e87f83a"),
    "tinybrain-full-ax-q133peak3-card-ab10-filled": (802816, "c251d317254fd6bbd2f70c7d1c4773268495ac1718f5009698937a543e87f83a"),
    "tinybrain-full-ax-q133-runtime3-compact1-ax22-cold": (802816, "1d044c45c98b51926dcdc27eb29de5978bb76eb1424e728f31346bf7507d9516"),
    "tinybrain-full-ax-q133-runtime3-compact1-ax22-filled": (802816, "1d044c45c98b51926dcdc27eb29de5978bb76eb1424e728f31346bf7507d9516"),
    "tinybrain-full-ax-q133-joined3-ax22-cold": (806912, "7c4463e48b34adbb7b3b77fd4967a4a000e0248b7cc73caaa60b742f7494c3ba"),
    "tinybrain-full-ax-q133-joined3-ax22-filled": (806912, "7c4463e48b34adbb7b3b77fd4967a4a000e0248b7cc73caaa60b742f7494c3ba"),
    "tinybrain-full-ax-q133-joined4d-ax22-cold": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-ax22-filled": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-ax11-cold": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s21": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s02": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s16": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s14": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s18": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s23": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s23-cold": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s21-cold": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s01-filled": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s03-filled": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s04-filled": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s05-filled": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s06-filled": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s07-filled": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-order-poor1": (806912, "d46ff5e884b72a12df7d15f1bbb6723a0378871ad87958dac93174ab146413e6"),
    "tinybrain-full-ax-q133-joined4d-order-best4": (806912, "a2f9716c1d884f4e2491f4a56d96ab57a897e86d32af74b7aedbc863b07e24e8"),
    "tinybrain-full-ax-q133-joined4d-s08-filled": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s09-filled": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s10-filled": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s11-filled": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s12-filled": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s13-filled": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s15-filled": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s17-filled": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s19-filled": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s20-filled": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s22-filled": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-s24-filled": (806912, "f88fe83446fa0fc2484882722cff3458014088dff973c4454c4225088180def4"),
    "tinybrain-full-ax-q133-joined4d-refill-attn4-filled": (806912, "fefbd332e2c280cae074a8275500ae1bd2e0c12e55cc84e93fca397388e6eeaf"),
    "tinybrain-full-ax-q133-joined4d-refill-attn4-cold": (806912, "fefbd332e2c280cae074a8275500ae1bd2e0c12e55cc84e93fca397388e6eeaf"),
    "tinybrain-full-ax-q133-joined4d-refill-attn4-s02-cold": (806912, "fefbd332e2c280cae074a8275500ae1bd2e0c12e55cc84e93fca397388e6eeaf"),
    "tinybrain-full-ax-q133-joined4d-refill-attn4-s14-cold": (806912, "fefbd332e2c280cae074a8275500ae1bd2e0c12e55cc84e93fca397388e6eeaf"),
    "tinybrain-full-ax-q133-joined4d-refill-attn4-s16-cold": (806912, "fefbd332e2c280cae074a8275500ae1bd2e0c12e55cc84e93fca397388e6eeaf"),
    "tinybrain-full-ax-q133-joined4d-refill-attn4-s18-cold": (806912, "fefbd332e2c280cae074a8275500ae1bd2e0c12e55cc84e93fca397388e6eeaf"),
    "tinybrain-full-ax-q133-joined4d-refill-attn4-s21-cold": (806912, "fefbd332e2c280cae074a8275500ae1bd2e0c12e55cc84e93fca397388e6eeaf"),
    "tinybrain-full-ax-q133-joined4d-refill-attn4-s23-cold": (806912, "fefbd332e2c280cae074a8275500ae1bd2e0c12e55cc84e93fca397388e6eeaf"),
    "tinybrain-full-ax-q133-joined4d-refill-attn4-tail4-cold": (806912, "29e4316cf75aa4a8ff095ba909c5e96d7219ca274bc4cae817dabcbc7d1c804b"),
    "tinybrain-full-ax-q133-joined4d-refill-attn4-tail4-filled": (806912, "29e4316cf75aa4a8ff095ba909c5e96d7219ca274bc4cae817dabcbc7d1c804b"),
    "tinybrain-sd100-pi2": (294912, "d7fb5f1c6c27fede40a29c10e45923bfe99e18abe52c549b44e667cebee8e87e"),
    "tinybrain-sd100-pi": (294912, "19bb511a350e4b5d6c4f4afbb8d3252ffaa3887bf986be00aa69c0e08052ff9d"),
    "tinybrain-haidass-check": (327680, "b7957a3b4cf9eb8e7f90056bf0380bc824c25cad758b1353ba31d395a9472b51"),
    "tinybrain-haidass-a": (327680, "d8f589f663ae0d07d8c81c0791013640b5c4b645947e397d2ccc099b062a0ddf"),
    "tinybrain-haidass-b": (344064, "0fe70117bdd143ab5a152737f8da4806895512b5ec5c745c104953513d156142"),
    "tinybrain-haidass-c": (360448, "4519c44135ee0af1205a8edc25dc3367c41a808aab94753752fae101546d2140"),
    "tinybrain-haidass-d": (360448, "2942cc780c51f58f5c283e16c746aec64fb82139663adeb39e810935ef6d548e"),
    "tinybrain-haidass-e": (360448, "a59180ab92390d2d0e638f9420017142f0f74fe70eef8ad4aa5f9d32f9d9aa49"),
    "tinybrain-haidass-f": (360448, "5adc8c0375861a90bbf01ad201fe1cc856b28a69a096aaac78b4c41773a1098c"),
    "tinybrain-haidass-g": (360448, "9b9d8c1233f49254e7222bf2c52e03d0e4df3764c810a3412bd4e405bd781c09"),
    "tinybrain-hd-small": (376832, "2750b3ab7b16b2bdf154b7491a7120cab488c26175e9b5434684c41f4d43ba4b"),
    "tinybrain-hd4": (376832, "0560bf4c5aa37124835b0b38a00df925b731b1bd4c225e4b3231f62a5574665f"),
    "tinybrain-hd4q": (376832, "e40193b209c6523c1d6f8e3d1fc7868724197f4016a16b43c5bc83a7005c6ad7"),
    "tinybrain-hd4e": (376832, "e6a05e924427ebb9e4fa9b86899ef3823bf4cf2fdb924e0a76f15b717732c7ae"),
    "tinybrain-hd4p": (376832, "6f16ec0a2e6e05eb58963e5eddb0182816a2a86a1a729729a902f9ac2c63ea96"),
    "tinybrain-hd5a": (376832, "fc67a4fa12b137728c2edc43e54e7f4cacba54f46b00c56b6b513f600360d71f"),
    "tinybrain-hd5b": (376832, "fc67a4fa12b137728c2edc43e54e7f4cacba54f46b00c56b6b513f600360d71f"),
    "tinybrain-hd6a": (376832, "f5a0ae13647478a1e657322ee02624f3082a59d9d5ad8f9322e0c65966403860"),
    "tinybrain-hd6b": (376832, "f5a0ae13647478a1e657322ee02624f3082a59d9d5ad8f9322e0c65966403860"),
    "tinybrain-t64kl-bsc": (376832, "dfb151ff54a677ddc6304d33cc75c080a2891358c27630cc898a0320628a7cea"),
    "tinybrain-t64kl-layc": (376832, "933ee31a3c7ea84653d4ad05cf28d4c24bd64e347751ef8dac600e3cf61b5c22"),
    "tinybrain-sd-jumps5": (294912, "57f0d3d112172f1b81a7b5c23b954e95806140cdb2d7bec79287af29a6e3fd02"),
    "tinybrain-sd-joins": (294912, "bb4580e60cf78188b1d576539bb209e4ab5e85a2bf1f02d3d5dd788b587c48d6"),
    "tinybrain-register-timing": (311296, "51fd59e1819c94fda9c14e67dba507a2c1b2df09078fe657a1b46862f3a44594"),
    "tinybrain-sd-jumps4": (294912, "f7bc550587dfa6435ab3ba0f4326ac7e580ee41155182323672635549dc7a2d0"),
    "tinybrain-sd-jumps3": (294912, "36d9fdc567e0c3a745e5a669aef890c9ee6624a8720389c0dfe5928fce473c27"),
    "tinybrain-sd-jumps2": (294912, "1f1bf6785b69423ef536c4ee60f8b16525cc84426230d277ad27e6c9817b035f"),
    "tinybrain-sd-jumps": (294912, "8df640758e9fc2fc72e18f4c3310c685d11bd57f77a3038161b5df5bfee58e15"),
    "tinybrain-sd100": (294912, "bc98f97add9f93f6f919cf490971fbeceebf4fdebc8620ba3e781e89a5ab3bef"),
    "tinybrain-joint-whole-v6-q6d-b50-serial-head": (753664, "08de7a95aec68ddea8a36b51fd645ac60b740b614b3dd5e136bb19186078f9c0"),
    "tinybrain-joint-whole-v6-q6d-b50-dense-view": (753664, "6a5298dee9c2b8e4540645610ae5baf1a60497abf6345f87d9077d3ec6f58513"),
    "tinybrain-joint-whole-v6-q6d-b50-dense-keep": (753664, "ed4368cecac72b85300f2e91ba401944ad7aaa325f3ad17430d27856787010a3"),
    "tinybrain-joint-whole-v6-q6d-b42-clock": (753664, "361fd7c4890bd21c5989d081ec9d2f46b51b54a51fca5a6470650379707e8cb3"),
    "tinybrain-joint-whole-v6-q6d-b42-head": (753664, "e6e53c1caef1ec8d11485ae19a25b4f6ebc9b489d07c62a1bcbc9ef42de4d8d8"),
    "tinybrain-joint-whole-v6-q6d-b42-probe": (753664, "94adf6f678ad1a39586b883881d46f448040462e7381248472e4f6fee8507f03"),
    "tinybrain-router-b18-rh048": (786432, "c8a16ac9d1fd097b825a82b00a4768dd5aa92caef7a4abee6b281af49660692a"),
    "tinybrain-router-b18-rh108": (786432, "e88965a0de5ed83a45459ded303e05a9006c1195837f861e956c1e40195c4d73"),
    "tinybrain-router-b18-serial700": (786432, "dbd30bd2e426fb7c853dc491fbcc0d679c568325be76ce82ac8ede53eab6bf54"),
    "tinybrain-router-b18-serial0": (786432, "86c3a100655f3ca5cf862d7e11cba6f86328c258fb2e093863f6ae94b0b1a389"),
    "tinybrain-router-prep-view-down": (786432, "0576f7754f3e0bebc649ab032a6a75522024d3f542c67076e94d0b3697aae643"),
    "tinybrain-router-prep-view-down-cpu": (786432, "7046bf3f25f5ff3143c6ca397d5d33c76bf9ccb9e80dfd1eb51b9d67e6a44cda"),
    "tinybrain-router-first-down": (786432, "a069884b24c6ba2a2043d141cc4be7ef30fb165ccbf5f3f6c452fcf975a1fe64"),
    "tinybrain-router-first-down-cpu": (786432, "6c1f7cdf60ca8e86e0d5cce146f13e0ac6e43305bff5f21075fd80897bc27e77"),
    "tinybrain-router-gate-shadow": (786432, "c4b70203efe24fbd0626e7dd1dcbc0f5892bb0eecf8c729e9e2ffa48b1fa8bf1"),
    "tinybrain-router-gate-cpu": (786432, "00d7db410856ec1ebb5ce6dd0fae9099039b7ab5b7a939471050665e82cd705f"),
    "tinybrain-router-gate-rsp": (786432, "9933fd5cfb7eaf8649812de198661e8ef08d0a662394e4f5e9475f8ed3f0b543"),
    "tinybrain-router-prep-pi6": (786432, "7fcb7a4a49e3ad2986bf4a1b0a60fd803a0e63937e61f583d77dbdfb72484a2e"),
    "tinybrain-router-prep-cpu": (770048, "acb0e316f06186770c5629860c2217efbbc3680606e40b6362048ff6f3f63404"),
    "tinybrain-router-prep-selected": (770048, "56dd349dcbaad41356878a79e506d618af2c2dc044ed16dd5bec02d97fafdc65"),
    "tinybrain-router-choice-b18-cpu": (753664, "e7fefaf9e416d48a48b24231bd12d49ad1799f641e7fff8e3a7c79ed5026a27b"),
    "tinybrain-router-choice-b18-selected": (753664, "bc7b989f691aa1de4682716c8ba58078e18a2cc3a677ff2d07ea238ae4d90126"),
    "tinybrain-qw-handoff-700": (753664, "735fc9df48ea6a7daa79eb756ac10eb10ab7a37be4e74e8a6d405e459e11af17"),
    "tinybrain-qw-handoff-zero": (753664, "df7cabc521031b1cd2dbbe69457b5809f1b4e4a1dd9006837e8e79e15c181e62"),
    "tinybrain-router-choice-b10-auto": (770048, "8178d55c88e39b71325c9cfe4e80e89cd2139da63a8ad8a7102bf572ba737928"),
    "tinybrain-router-b10-view": (770048, "cfc135b5ef4b1625fe42ff2188341ba8f84195b705855973bc2e04cc135bd061"),
    "tinybrain-router-b10-copy": (770048, "95d71cebb90df84e8ec780d85f250c3fd19b9729689a97a76875e3bea45f86dc"),
    "tinybrain-router-b10-conflict": (770048, "04216c9c90b5a9444d69add83ea6cb069fdae7e8ef73635729f5d5e8ec49db9b"),
    "tinybrain-router-b10-clear": (770048, "365d553ff825e52902d79af5fec1d068acfbc40268e34443aa3008e90fa608e4"),
    "tinybrain-router-b10-prior32": (770048, "7cd00965996f50886ac902290a17243eb25c396193b61b21d4376d646654cc99"),
    "tinybrain-router-b10-prior33": (770048, "c8a865f777ba92476988ec6685e8a8655768fcb0138890bf179782b141853e2f"),
    "tinybrain-router-prefill-control": (753664, "f7a672acb55ef4ab92b1726bad2b28b7e2ef7fc9552c10668bf43f143c2f6baf"),
    "tinybrain-router-prefill-active": (753664, "7fca3d1d2da3649712343e60a653bda3db4ba95cae69c6626461e60b47a14731"),
    "tinybrain-joint-whole-v6-q6dfull4": (753664, "060e4205135fa062b74cb80bf016e7e91f7046d8040915c6075ce7ec57413d48"),
    "tinybrain-joint-whole-v6-q6dfull8": (753664, "c7b116bd0df62173a94890f0e6f05f37eb2430faa37e8e74e3e73658ef57d51c"),
    "tinybrain-joint-whole-v6-q6dqueue4-events": (770048, "a4f06dce072e2944c9cb3dfdab860d8f64603e846f39df1d886bd27c4625898d"),
    "tinybrain-joint-whole-v6-q6dqueue8-events": (770048, "94165e19abb9730bbcbe702ab6da9638b51080e0262143fbc7ffdda9a83bb09a"),
    "tinybrain-joint-whole-v6-q6dfold27-four": (770048, "2eaf2cc4c344847d4d1cdbe692bd195c7dc319f007a785a0dc9fa5bcce8a32dd"),
    "tinybrain-joint-whole-v6-q6dfold27-eight": (770048, "00552f5f35d4d22f3c5f533e4c4fae7e3cba3bce7409a422dc0070be15df8072"),
    "tinybrain-joint-whole-v6-prompt33-first1": (770048, "473747915e2b8442d3bec147f5cc993a4f0871403150a3890bab5830b954a06b"),
    "tinybrain-joint-whole-v6-prompt33-first32": (770048, "32c5b86e000de325e1b8118cc2a1d283e752123c53b12af8fd32f99650cd3736"),
    "tinybrain-joint-whole-v6-prompt33-word1": (770048, "455fa8f096cf2f4cc227f41d2ba2b9dd8b332aa7addae68714c20c02632cc42b"),
    "tinybrain-prompt33-ready16": (770048, "e0795060764b72561ba5908813e090a829b06b474be0ed49b898a56273409a64"),
    "tinybrain-prompt33-ready32": (770048, "e3decfce78e625764542801e43d50332e87f405b18e0129af17bb13d61bfb8ea"),
    "tinybrain-prompt33-totals16": (770048, "7c9a49fc74e47402dbd1252a8888524dc2f1ae875b227534f4e2f135c41e4b74"),
    "tinybrain-prompt33-totals32": (770048, "c0cc9ea0a6da5f8526943c6bac11fe367153e73a76148ae62217d978b593c275"),
    "tinybrain-joint-whole-v6-prompt33-word16": (770048, "0a62511089e7e4dd272560b13d9af766f529cdaef3b9be19c938f691a1e36a2d"),
    "tinybrain-joint-whole-v6-prompt33-word32": (770048, "3188c9b838eaff5a3fe626e8599d7b014db428c401f7a2821134a540b3b3cc16"),
    "tinybrain-joint-whole-v6-q4wqueue4-events": (770048, "633b6ea21313ea94640f9bb4e03bbb0a38e34977ad1dac2abe48031945a685a3"),
    "tinybrain-joint-whole-v6-q4wqueue8-events": (770048, "b02e07a3868ea28640236ad79ebb7e62708be5ac5d9310f900959b4c39f7a81d"),
    "tinybrain-joint-whole-v6-q6sched": (737280, "4f9d10be36c4a930b83d917f55ec53b3b829efd560e843691f2223e3fe9a430a"),
    "tinybrain-joint-whole-v6-bank2": (737280, "8b5fe5de6f1dfa39b0761e4d6e64492a6e5a4a0543c436f61795439a7970475e"),
    "tinybrain-joint-whole-v6-bank3": (737280, "a616d5e8caa8aabd4efb69bd4b2ce3440d3ce8254629a163364178519e4bf048"),
    "tinybrain-joint-whole-v6-observed": (737280, "b77c539bb27c010a0fdd49b6e049828844de568aae1376f609a27875e3389c7b"),
    "tinybrain-joint-whole-v6-rebound": (737280, "4320c5d65478d3ca156044c51a0cf4d027c1336b43066e43017b84b4beb3d3c3"),
    "tinybrain-joint-whole-v6-split": (737280, "2bee3948f5ab24d3b3de1fc2f30ee51f38ab7c5200670b1ab9956b7aec9f5cf6"),
    "tinybrain-joint-whole-v6-strict": (720896, "54aad2381c8b4e864100acf7f511f2a5bf25f5263f86b4add78199ec8d08dfa2"),
    "tinybrain-joint-whole-v6-cold": (720896, "44d0c36fb1c70ee89946adc10e2261a0932edc923fe193126a1db5dac14b019f"),
    "tinybrain-joint-whole-v6": (688128, "5997c40d93fc4abf77fcdf14d1f97a8f13ff672ee9db3834c2008b90d01b672e"),
    "tinybrain-joint-decision-domain-280": (688128, "e9f8d023f29b59862c75da2ccc7db562deeb13fa4f320a5b30ab8e8531d7cffa"),
    "tinybrain-joint-decision-domain-700": (688128, "c598703068d35f576aa5cf26b04558050365a692648f6ed74b99f83a4f4c8a0a"),
    "tinybrain-rolling-range": (655360, "0e535a9fa182dbc3ebbb00deb2f60e998a26d76e9bdc9d0ad6d07e415aa9cf9f"),
    "tinybrain-rolling-scale": (655360, "9c8618a35b6db9c53a91075b722e57c58dfe35e8186608211a56096fdce2d3eb"),
    "tinybrain-sd-probe": (294912, "a0ce8d32bf640f85db840e1ee49203229759dab45d52ecee29d6a7ff9966ef36"),
    "tinybrain-sync-pairs": (999424, "1fb1f906ed30d3e7bcc663c70c5c2ba142efe171510273ec9ae0e19b14f24284"),
    "tinybrain-sync-fold": (999424, "9093ee3473afeba87c056a3444a656217f2d884551098ee4237277738b551029"),
    "tinybrain-sync-landing": (999424, "88581189518bdccdf1efc581b3cba0d8b0eb59a96d5d59d1267bec3ccb43f482"),
    "tinybrain-sync-bound": (491520, "29f4674b778d154a258995be67bebef9c70d1f3af9ea86281a2172b993df2826"),
    "tinybrain-sync-weights": (491520, "7931bf67d317d81cd41eced86cff07adb7ff4975bc29b663183cfb6b3a47c0ff"),
    "tinybrain-sync-direct": (491520, "b68a056515d76d10f5b24ae3d3ac4cad18d2661c561f268933695ce760512c13"),
    "tinybrain-sync-router": (278528, "bd168501b917592fe2b770033b431591a9b0481ea58311ee409719cb20216cfa"),
    "tinybrain-sync-lease": (999424, "70d8cf45f69466dc8119ec2292bc4eb477c7c60ba01601fdfb77548c61d4f81f"),
    "tinybrain-sync-order": (999424, "53bb4c3e51af933fc890be2c9c6af983b5ac09d60a5d2f69d27e95773c67386e"),
    "tinybrain-sync-profile": (999424, "732affa5ec67343e827b61d520163bb9214776ea65375fe802363342b6872d45"),
    "tinybrain-sync-fanout": (999424, "f1cf46a0e8163604b625f3e62204c686e7eaacac4a49cb0f9186432e39804f84"),
    "tinybrain-sync-reacquire": (999424, "c612416c2161fad1457ad0d89d9514a4bd78b90359c693263ffad7387cc59867"),
    "tinybrain-sync-select": (1327104, "1b37fe5602a27b28f99b8c599bd987db5e39b7de9d0326e074e4f938fca8674c"),
    "tinybrain-sync-trim": (1327104, "b1710040e6a8d7bfbfa87e6e584b105011fddae535f2040173a854347443db58"),
    "tinybrain-sync-expert": (1327104, "36c3b380fb93f9486f48083ec2b46cbef3ddf514ccd2c7f01b94005fdd7c5f69"),
    "tinybrain-sync-down": (868352, "64876a66d597938fbd828fa2c59b6569da9b582c69f865b38fe7c56e9360621b"),
    "tinybrain-sync-swiglu": (294912, "f28d75d2811f8417c19ad18ee66fcfa079719b3b05be68a38fdeb204b46f2c16"),
    "tinybrain-sync-value": (737280, "eb6d9589dc086f7e89cb8beb3044f383b07a8bda3a698fb4db47ff170c4bd258"),
    "tinybrain-sync-gate": (999424, "d87fe9c5994445fe7fb803eaf50afa3a113f0db36a40162dac36288d2d5df492"),
    "tinybrain-sync-head": (1048576, "bd37fa2a6ad4ef5ec09f665940e0dcccb210bcecf855af1dfdd66a6c27c6311b"),
    "tinybrain-packed-expert-half-cache": (1343488, "ed092b85a7fe4c7383c1a838449d3fa67a34844566b9977c5d5764cba7f7a80a"),
    "tinybrain-packed-expert-cache": (1245184, "11f6e893077fa03e2a120415d6023933c29e4eed7620379a916d0db5b2973786"),
    "tinybrain-packed-expert": (1245184, "0c5abb92e4be5dde1efdc4cd996dad8a68f15da8ddd7b4080ae40a4205bdfb3f"),
    "tinybrain-packed-expert-half": (1343488, "b9dab0c4ab5f03da12dc2d146eaaf550c714d29700befaa2528c2a988f8602fc"),
    "tinybrain-packed-prepare": (819200, "7f2071153a85eb5dfc2db9e673f601a3d0125fb3f4be9f0d4df54f4eae8d9b43"),
    "tinybrain-packed-rate": (1048576, "26c223ac941f76f54336ae63f68db2914d848d3b5e7b864dbbfbcc84d7857984"),
    "tinybrain-packed-attention-timed": (294912, "6e58794f4a740a046d6fd1acf57fc4e9c35c5f6251e3a5f8f1b06c5d5b9719f7"),
    "tinybrain-packed-max": (1572864, "e56b0046df13d2addc20eb6734ff4a11a205dc5a6b7bfe4ca22578cb2c88e08d"),
    "tinybrain-packed-gate": (819200, "5f3ac3d176e9eb69387bc22e499fb8625ac177e058d30dbef1be0864569e7c16"),
    "tinybrain-packed-waits": (311296, "2514f38063202da021cec3ccdd6e3ca6cf62d69a62d2179735b1bb0202474e89"),
    "tinybrain-packed-control": (1048576, "23b4f92b051bd42a775562195b25b37e590c1487cf65a01542da4d817cd86af9"),
    "tinybrain-packed-cache": (1048576, "66689b27b2dc84c2c7d947505b6e7b282f81a5fa28f08b280f9f77ede184428c"),
    "tinybrain-packed-dependent": (786432, "e55414166dace4b2e7e53f80908bd909797da9b663523d585fc18f5ed6b9c66c"),
    "tinybrain-cpu-core": (278528, "5a32a4501055f73a9a46a89dc0a227feb7c186c55b07f78dd72549140ec570a9"),
    "tinybrain-cpu-live": (294912, "2215f80ac5281b1c42f8beb6cb2269bacf947aa12182031ca8ff46d699b12bf3"),
    "tinybrain-packed-overlap": (311296, "d4ca39afb098d57d36ec87e10ef0e1fe1f903794eecf610d34f182bf054b2f45"),
    "tinybrain-packed-timed": (311296, "0048562e2bcc87f94e0c13cdaf0c870b91c2409335bf7ee58717da3dae3ff77a"),
    "tinybrain-pi-packed": (262144, "9a4733e9b982d3a5067584e719aec49b5c5018a896982b6b32f7ba614a090209"),
    "tinybrain-staged-gate": (278528, "91582c69ebb405323817b113f2c309feb974d125a4da2fd205cd5c658fe9d3fb"),
    "tinybrain-staged-share": (278528, "e3435b7f1ec666e46ca005ff3f9f3edec9044444048134bf5215fb86b0232083"),
    "tinybrain-staged-use": (278528, "c4b75d9e71b5ac73522a98a728ace425b5741a810334cf48fb497f4a1b9a3b57"),
    "tinybrain-staged-pair": (278528, "165452e76cc48dfad330742ed9f00743446352bb0a066961b4b92897311684e9"),
    "tinybrain-staged-native": (327680, "f7bd0ed8d6618530f8312825a810538e241ab7b3fb192b0a48baa25c3f3f94e8"),
    "tinybrain-staged-direct": (327680, "f32a379f70a9ea88ff73ea8089055ebd326a3278d4abb8fb10c2bd08941215f7"),
    "tinybrain-staged-mixed": (589824, "22fc296027b8ea32d10e2fb62ee49a959b325f4da782d9a3c04e45a28e0fb8fb"),
    "tinybrain-staged-mixed-direct": (589824, "22502b634db39ba99b921e3555d366d087d45f12a54a913cffd3a87102ee380f"),
    "tinybrain-staged-mixed-trace": (589824, "d2a36792a14fdf8f53f7c15dbb91af56c7d21e355c2ab0b58c2dc5035f880f29"),
    "tinybrain-staged-mixed-head": (589824, "25e9c68d6b5d15deaf9a3e331acefa4ab42d126fefeae729e4170005299fbfa7"),
    "tinybrain-staged-mixed-all": (589824, "548c9e7adf79a03e883c30e91a6f9486bd147c3dba862c9360fa076d1c74834f"),
    "tinybrain-staged-three": (589824, "aef3f1459a99d216011c4fe7f482dc523970deb110647064c5c7e91e5c628cbc"),
    "tinybrain-staged-resident": (589824, "ae355b7750d3aa707798bd586c02226a70c841a28c26be41296984d5c83e34da"),
    "tinybrain-staged-resident-attention": (589824, "d9513b8bd093a6ff98d4c1a8a3855787073da58a2be10b4f43f4b5cbf6ab0e3f"),
    "tinybrain-staged-resident-expert": (589824, "dec95f0e5f3b0bf8462d545f7768750ecc9982e106a5bd9347a5a6ca98acd648"),
    "tinybrain-staged-resident-frequency": (589824, "efe40f8c5d7ef241dbf153e0af042e8fdd5eea1ee9df21f993e80f8da20e518d"),
    "tinybrain-staged-resident-sigmoid": (589824, "a1a4b892bbd65e5bb2e25dc4b4e6edc9ad543fe9d6c69e07a51b4fa38bf65953"),
    "tinybrain-planned-resident": (606208, "046da212cfa0f44d6456cd38da54baf9fae21d681e1a384f116e8d3472ace8a5"),
    "tinybrain-live-resident": (589824, "0d1150dedf935643e6cee3d6dcc722547bb1d5bc3e9587092a9832377452a48a"),
    "tinybrain-live-cold": (589824, "21e7b886778ad4acc8ecaebb67c757d71c2214cd78f9d17d708b6d08436b847e"),
    "tinybrain-live-slots": (589824, "b669d564fb233967ad21eaf630b7f83057532eb4b6e417e960ca55f09820bcc4"),
    "tinybrain-fixed-slots": (589824, "16d81098240bde190760f35541c6b9a605e442ce254d6e57f5a0189384ec7308"),
    "tinybrain-ahead-active": (606208, "e4f8d53e96b8d262d8c1c9408381a57a721d47b0c6906cfa304b6a0a093f60c2"),
    "tinybrain-ahead-serial": (606208, "2f187a5d282861ddda1a3a9dba6e62664aa6101270413665742d31327e7e2482"),
    "tinybrain-down-active": (606208, "9899c03a149be98dd8311f4d60e180b49b1ad5e14ead4fe60ba14bf891675413"),
    "tinybrain-down-serial": (606208, "d03fd37caae419767eb38e4621b7b5b85a362bbf30698327b2a135f836581f6a"),
    "tinybrain-head-pi-active": (606208, "4ea4093d9e07f5acfe5c05b87ef0cf1f8ec7ce28929dc225560f00736ec7fc56"),
    "tinybrain-head-pi-serial": (606208, "7adf7c84a28abf227580a7bc2a2c257ca792de680564d89d9466df8bf9bf183c"),
    "tinybrain-joint-guest": (622592, "394294ae13177e5c2ddd18755029007803ab7a596ee8ab49a4524daf1247f67d"),
    "tinybrain-joint-placement": (622592, "53e6f9ff1d6f76adab2e4c375c2177efad133e65f018dc8aa5b0f6afd6363604"),
    "tinybrain-joint-exchange": (638976, "440a8fa3d991b438951d5d2dd4ae62c0200d8ad68bfbcd4dce566555e762f492"),
    "tinybrain-joint-fill": (638976, "645c11af34559304e27da81ec8ecb586fd43feb11c4b25e58a5306586f346352"),
    "tinybrain-joint-b10-moved": (638976, "72fc806755f6cabce0a5fa760469f014de18c98719edd9704cf248fd8a1176d7"),
    "tinybrain-joint-b10-fixed": (638976, "fe90f27d30923604b22c179f117e251b61191ec1877621208e7e92b3e2268971"),
    "tinybrain-joint-b10-early": (638976, "d80cc60f5809d1b79b85321333e8d55fa2c0064d2cb978514ab12a13448a3091"),
    "tinybrain-joint-attention-active": (622592, "d4295ae9f026bbd1e8839e9791a862b3bbb423eb67a1127c294f1062216712fa"),
    "tinybrain-joint-attention-serial": (622592, "d34e990561c411dfdfced11700931f862dcb2c219196e85618b970feb3b465f6"),
    "tinybrain-joint-address-clock-control": (622592, "7f2caa1f413686c1687e4c14425a3b01c2633b34ab7cb94d07c508a805e7bc89"),
    "tinybrain-joint-address-clock-selected": (622592, "a90987cfe1392abf26146d9162aee9d0bd531929fafe249b185b351f20c8decb"),
    "tinybrain-joint-pages-control": (638976, "1576450add4f7db6b6d2af92cdba080e0cc6ca25a883c7c976066519af74bffe"),
    "tinybrain-joint-pages-early": (638976, "40495f7fc0986e82d43b365c000b4d7c631ec878b55159ca915f7346ed3e5bb4"),
    "tinybrain-pages-control": (638976, "c8c98700784b45ac92746f9704e3b4066ead44c51a585aa664f97497b82139a5"),
    "tinybrain-pages-overlap": (638976, "eef29f25974c4e5016606b31c8f5cd86e559776d67d0840dfe132197db883c68"),
    "tinybrain-joint-trace": (638976, "c6ee9288aa804a7793d96ac23047a239fc8357549e172ae1d032d3fedcd561ae"),
    "tinybrain-cache-range": (622592, "ce93bcf2d54e32fde398025f2450fb1c56f6c336b0f70a5be46f1070d24010af"),
    "tinybrain-cache-index": (622592, "5993c9b9d42356cd644094a7bc2f8948e704c37ac9bbea7d2e6cdeadbe987942"),
    "tinybrain-down-pages-control": (638976, "931bedf2008710b0223a75f884350e4fb6ec0b757d6f79d21eaa116025a36613"),
    "tinybrain-down-pages-early": (638976, "ea4b62372364bfb6568beba604a1e74afddb4dc1efc346a505e482c1344d5093"),
    "tinybrain-down-cache-range": (638976, "1654941f540c4b708ae0a3f991be47ff032622f020fb0bf5b0a3aaa26674a566"),
    "tinybrain-down-cache-index": (638976, "de00512d3bfa0f917b5756ff654b124fe30343a030e75773cb1b33e6bc6cd468"),
    "tinybrain-down-cache-whole": (638976, "90ffe33dfafce71bb2a427a76d51902135572404a2d1ea2794a315912d449099"),
    "tinybrain-down-cache-scale": (638976, "33d2b11d716b2db0df60a91c845f4f60cb7c0bea3fa916605d92cb374f9f953d"),
    "tinybrain-strip-cache-whole": (638976, "f32241bed1e37d407fe288e2160acdcb2e20648b48aa321de84f0c5371d85451"),
    "tinybrain-strip-cache-scale": (638976, "ee573b683e6076f48c9bf7301fdd75d7b289edc8026d94f8c167dd8d89682ac7"),
    "tinybrain-strip-stock": (638976, "ba5ac531d1bb9bed3c2b440c0c8df144b06f08e2e5a033be8f883e8f908dac0b"),
    "tinybrain-strip-strip": (638976, "e9455c51114db6799c1a384e93e70c67c2ea47dd06900e0288a87de3b9f5a1d5"),
    "tinybrain-joint-ring-serial": (655360, "6ed96797d4ea19a4c6ad7a0523bb1faeb6b33cc3ef2b3e1f6c6f86a0ed55835e"),
    "tinybrain-joint-ring-rolling": (655360, "c4d9be89eb82bb5297d494db6720439de25ffc7faa4267852cc9603a9a7dd868"),
    "tinybrain-joint-mixed-issue-control": (671744, "86e9ca482db6c9dcad4502a8b51253c1daeddd461229201554a8608ab46c4b44"),
    "tinybrain-joint-mixed-issue-selected": (671744, "16dfa308db5d4888e114ad65ea42eb69a5c0475298642fbdeb46325d9bc840d3"),
    "tinybrain-joint-session": (688128, "9c965e4ecbf793a9dfece12ab22a11e941974e98e39049c7372cb9cd4f771f60"),
    "tinybrain-joint-decision-single": (688128, "7a459b27cec8fb44380c6d507f3740068ec5894f038fe8f5d7ef35f4c23e39ca"),
    "tinybrain-joint-decision-two": (688128, "5f7c0830c1bfa6f6ee3990af3640425adcd90416885f2f4840d694780f45aae4"),
    "tinybrain-expert-pi-serial": (638976, "f9594fcd113b0b1dae3e41a49b4affeab0916a67bdc08cb7bff4fa1ff7e6ff86"),
    "tinybrain-expert-pi-active": (638976, "57df46f746d383d5099e83ad47a5e186b3142272bc2d8412c597d07721a97c39"),
    "tinybrain-joint-carry": (622592, "9986795ef64f37d33e8b68eaee24882ed2442166f5142d6265783a542154e28f"),
    "tinybrain-joint-homes": (622592, "05fcaf406e7ceda7d262ee84ac31f536fed4533cb160e7601f7a73a4e55c0385"),
    "tinybrain-compiled-resident": (589824, "108410cbde9104bcb12e00c92b990612e3f9a0f3a11fda5756bfb2138aefa4cc"),
    "tinybrain-staged-resident-b10": (589824, "680f41c4b12aaaa5262a9488d6ed33fbfb83e370cbcfc9727656abedf4511bb7"),
    "tinybrain-staged-resident-b10-frequency": (589824, "d7e3dd1dcc39540f66ae8a6314008e31a80bd6a1a7bc0c747a7680c40329542a"),
    "tinybrain-staged-route": (589824, "564e4307849079b7743110be4fa4488d7c816c4f45d5c80b66c3b3b98661259a"),
    "tinybrain-pi-tight": (262144, "f36f7dcd2b17f6829513829252bb68d4b3e6d3b553f6c156b0ab63f413ae50ca"),
    "tinybrain-affine-usb": (311296, "08958fabd2f4ccf525c1fb087d061574302beefe636686e44805755cb51ae8b5"),
    "tinybrain-token-trace": (409600, "e9ee109b17dd79568aa3bf23b23f8631be26263ded7e2ca01eb3a73ccbcb7cdb"),
    "v6-grouped-checkpoint": (671744, "7991d07580518f54ad1ef4b086c38fbf058d91b9e331828facb7f4a6819b5628"),
    "v6-output-checkpoint": (8175616, "d23f4a1db69031cc08252cbf3139ab47bb4f9c7a7e0c347799c188d9579f08b7"),
    "tinybrain-sd-trace": (409600, "399c76e1c5aa811eaa2b39de0e4ed71e38764479e0ab91b157f89437c7d0e778"),
    "tinybrain-answer-serial": (409600, "2ea5e973243361722344f42a2871632698e776966be1b4c981770e2be797724f"),
    "tinybrain-answer-overlap": (409600, "06b2e5da1cbbb1baef9bc79c907d848095f5600d868ab4d9fb7b234bfa90bd93"),
    "tinybrain-answer-q4": (393216, "8911be6b52a3b711b0b47b05a40c9d0f77617d63cdbfd2751fda82f1f2865af8"),
    "tinybrain-fast-close": (344064, "b722f74d20574f9885b3d54e919886117e8af898887dab78b69bc702131a8f4f"),
    "tinybrain-q4-bands": (278528, "13012e627f65026a34f5b04f4a876c8fda8cd7c39b9817d78cbe9f78187d14a9"),
    "tinybrain-paths": (294912, "46b5f7affcecb15965a285d2f35f0a95e30d4916293a9c7cc5a50e230dad6cf9"),
    "tinybrain-staging": (294912, "89326766856a1aa71bc28cdbc9446562ce87e9b94ad22b7751da31f3ed0bba5b"),
    "tinybrain-stage-fast": (294912, "bf44790bc24e7dcfba93e5a2585e6191212658c139b1844d31a4ff7aa54c33dd"),
    "tinybrain-inventory": (278528, "530ba1a93ace38136560e63a4439d433e510ed44297a759681054b78404ee9e9"),
    "tinybrain-answer": (393216, "d8dc36260a886b4ffc9bb67f6bdbd8c1c775a9e7bd1c2abb1ad755dcbf6fd329"),
    "tinybrain-answer-fast": (393216, "6708210d8ab80ddced9cc17055e28821b84fb3163c0d7c6d9a4af7e8d5cccd79"),
    "sol5-submit": (278528, "e193b9de69cd892fd6c78aa8b8d65ac048113d570580a2493185c6afed3625b2"),
    "v6-attention": (278528, "69ca36a825431c8164c351fe3961359afbb086d411ae04ddd20fb49bf306a694"),
    "v6-attention-append": (294912, "b3006447b8957226347e5c07e48dc15668191a839830a99081e2f87ed3377194"),
    "v6-attention-tiles": (294912, "e8185b064ca437d20e78476a5d16a8c90374a3a28a1bb028d4071af1c86d9865"),
    "v6-position-append": (294912, "d721d0ee2022c765d7ec2deec0d8263019e00948de09ca72131229c7805a5a5c"),
    "v6-consumer": (278528, "d3a041fbb3577b3d5a8274a05bc4c47ee93264d988d2e7b387c4d603306ee902"),
    "v6-consumer-pi": (606208, "6eca3bf7889e2c5aaf4b8d5eed6e1a40a1bad6dbcc4611e03cdc1b363e1182c0"),
    "v6-consumer-count": (606208, "cd229cbb22b9a9ea7304fe6db86d81218d27ceb1578e71061c86c881ad2d1d57"),
    "v6-consumer-stream": (278528, "41e21f55b7a88e78daa11bc0d5d13ff1b3412c764286727e08358c9b69887a25"),
    "v6-bank-pi": (950272, "c6dd9537be8700fa2f1264a15e7990296cc5f9bcd5630fa80f83bd586e1eabe0"),
    "v6-activation-carry": (819200, "106137c38e3847bb51493b9857a387b33ca899d5364daf2ad33063fcc56e1269"),
    "v6-split-checkpoint": (671744, "a57660736cacd51d3bd272fcd4bfcace046e05207d8070d9c0ee8f36c321a23e"),
    "v6-k3-stripe": (966656, "b6dffa2756d7d719f147a7f7bc3a1e63cde8321c84bb3c03e7cb0b5720b0998d"),
    "v6-k3-color": (966656, "0c096a3597037f2b82d401d24843fbfdf1d21731c6139a8c9d0921b0bda455b2"),
    "v6-qkv-train": (1359872, "492df3f2fefc1cca837201069f13a3dcf7c6e3aedd47d32752dbcec4166dfbf2"),
    "v6-qkv-train-scheduled": (1359872, "7d67fa8c1249c91dc6dd568244c916f78d73def7404fc8b5462ffe3e76963aec"),
    "v6-qkv-owned": (1359872, "7d0be84a70549c9639986d77257d1ad7aa15bbd6b372d7aab5c92c43c2b3a7ed"),
    "v6-qkv-layer": (8175616, "5bac7913f48cc0df8492099b4cffd22012c2383bc41731d5897fc7661b650051"),
    "v6-qkv-wide": (8175616, "fc8dbc83507c6a97a3875821054df4d30e9ca6a965d169aeb8bfc68427c38dfc"),
    "v6-qkv-reduce": (8175616, "cc5443a0a35460041632b7bda06920551b94af3470c7f4bdd4648347448bf62a"),
    "v6-qkv-context": (8175616, "60379945eb0889a4f809ea80d9b7544f8721de4227814cd41d20474fd4d14823"),
    "v6-qkv-distribution": (8175616, "379bd71bf3981a7b7093b2f7bd8aedea864ed04863ed80fffe017aebfe82d84d"),
    "v6-qkv-concurrent": (8175616, "5016466593cf627eb634e4aab79209216916d4d250d62c39416e69cdc508c0aa"),
    "v6-gate48": (671744, "0e4da18fdb0d9c5bf9910278c5cc1728afc666c38c13feb7a6fa8b049f401059"),
    "v6-logical-order": (1081344, "8e131d6138aff9ff317856e2a39b0388eb9f1c137405cb1e2c8ec24d05c91217"),
    "v6-rank-transition": (1212416, "2fe90e449b4d44dfdc54d39ddf932191dd35f87b52e348b9ba3af17d89fa88f1"),
    "v6-scale-real": (278528, "5fe7b2053f8259f705dfd8fe08cc08c3d011826ea7fe070bc1f3211bf2afac0d"),
    "v6-prefill-pair": (278528, "11a0d9fb95a9efea10f3935d29567de6e412bbda0bd0e33478f879cee7f7c531"),
    "v6-signed-pi": (999424, "d4d6b6998131181966c34536ff28378b5647238d3d5f0516bb6674e77979cac4"),
    "v6-head-pipeline": (999424, "20120fec75aff7054cf6894ef5d15c137ee28a8108df144efccb3bac7777533d"),
    "v6-body-scale": (557056, "04a5986f8d0659a9893b50b2785f7b2e08501950f240b006de796fea84030302"),
    "v6-value-q8": (589824, "7801eeab49a3a0ec5c43e628d0423b0e69a0743eec213e75b292f0e176bf340b"),
    "v6-value-multi": (589824, "8ae597685813b99db66ceeea28c89687268e19c6025d0bd7a22de46694fca12c"),
    "v6-value-decode": (589824, "c7d4e9f15a9886f076a4af1cd9a7ccec6ab73c9d0e638db3d51fe169b2b52c32"),
    "v6-value-ordered": (589824, "8b03f1b613d4caa0b893604a064a44f3cc771bc58776130bc523b06e856648dc"),
    "v6-value-block": (589824, "7576f4ba4271e2be39ad550fd4b7a80ad305970d40bf80e145d5cac32203585c"),
    "v6-value-exact32": (589824, "ec9d821b7aaa1ac8aa79484f55d5a2736bff64f4aed4228a869a7450931c126e"),
    "v6-value-prompt": (589824, "1b983192034ea59076528c0a955dd67adab6368b05ea323c753e973cb7b90b12"),
    "v6-value-exact-pair": (589824, "d1d77f5808154d10c4ab3fb8e2a7d71d75c7f862e8bae66012ef81ca0c44a0a3"),
    "v6-value-pipeline": (589824, "9062bd80f7394d7356710e4ad9ebe2a28ce5a46b09679cd9fa9157f0fde805e3"),
    "v6-value-rsp": (589824, "806a69067847fb7faca8e5a3d00b9a8319d9cbae52727a8fe2a5c71c635b110b"),
    "v6-value-a12": (589824, "42766ff24166abad0aa7db447f0b1749ec2a5859a28f3d3d49d81aebc83f9e04"),
    "haidass-acc": (6029312, "d0ab7eb23e52f7e83e15a793bcc944a0eef0da907d530e98b8cdcb9972644b01"),
    "v6-early-router": (262144, "c15553c338a6ba05a25e5dfea3b63b63798d2a587a17418dc48f7a5b1b1dec2f"),
    "v6-router-layout": (262144, "2c4c051a33559d165829048aec0888bc4952ddb602e63c32b18220aa4d2d5c41"),
    "v6-router-hint": (262144, "93a53ed8b4337e799b8d0c9c989e997538c6d0374f733e80e09a5ee3e1636585"),
    "v6-hint-landing": (704512, "573b694c0ad1b5aa460d39bcc94977fa3d4b1c39d8e15d09c9f20e96b1509d02"),
    "haidass-acc-family": (278528, "f3951e89be59eacd6c73a4843163ff29a9f4cf1758edfafd3f2f126e314b36ba"),
    "haidass-acc-active": (1179648, "0f4a811e83796a1869bd91c348c14f86d2ed5f91ad77a89139d83e07063ef583"),
    "haidass-prefix-row": (5767168, "d27865855978a53126146b78e89097d40a61a70e48791f165853a5e1f7461f63"),
    "haidass-prefix-panel": (5767168, "e296fc3e9f27637f7ba3a99b1d05d9073f3094727b038948655bbdc8f0b204c6"),
    "haidass-qkv-reuse": (5898240, "2743135e375d564e6a52e05265dc152035e73b97bbab8d27a893017b5baa068c"),
    "haidass-row-pair": (278528, "290e40526ac6025584bae260190922561c635fd12b79cdd994eb7ba2186cfc96"),
    "haidass-pair-active": (737280, "073f631c82c3369c3fbf3747cc7cce78a9c6e62e82b33554d1a970a698fbc0da"),
    "haidass-gate-sweep": (2572288, "6392d21170591324ba8ebbc2188f59c5c613ff57ab7a578f3849c7e5dc9d9c6e"),
    "haidass-consecutive-gate": (2572288, "932897a46683a8c7c0fa9fc8cf9d9db416228d64eb0dfb4598e864426b45770b"),
    "haidass-pi-reissue": (6324224, "78e642d9cd8b1324976679c658a2ecaba987c1ebb25c12da98b65761b4ab7b5f"),
    "haidass-vocab-window": (770048, "a0bf68b88df11a7b31065b6df63bc8c55b4534835658c720111999b829edc6f3"),
    "haidass-vocab-pipeline": (1228800, "e20c1ce08df73407ffe0f62abbc2189d6cffbf6d1b18d9c2715d7510bd8e6f06"),
    "haidass-vocab-sum": (1228800, "a707b0efe92cbf5b75d52cd0e6c82eeeb0810a375c6ebf9fca3ddbb571de1b9b"),
    "haidass-h6-window": (2228224, "e44e770c3485307a7dff841f3494352fcb80ede387797c81715d4bd7415f04b1"),
    "v6-head-stream": (2867200, "dfc6cb37d8f82e69022ec07d5454801c26d97b8c1df4691b5754f48f6386e860"),
    "v6-head-signed-stream": (2867200, "eadabda3a2b201a4149d16d1feeb772cfe631f50966153f018bbfe059ef1dc93"),
    "v6-head-sd": (2867200, "32f7057950e8c29b04be7bc63e1c3eabe771380f877b61190e6803bb493635e3"),
    "v6-head-bounded": (2867200, "370c381988f6ee250005f73285f43a3eb5c2af76797979e2935b7f0421434856"),
    "v6-head-scales": (2867200, "aed57fd3730f22cfe63fd7765dbaf2a70054c64c1f8fb89719153721fe827f76"),
    "v6-head-dual": (2867200, "4b13d95a30baa23966f990162e6fdf959d610eacdc321a9eda6f6efe5621bb7a"),
    "pi-placement": (0x480000, "fa8b4b14456f3f6a8cacfcb714e302954e956b83a8d34e84bf77ad10d21d6ead"),
    "pi-scanout": (0x480000, "12b899f6a4ba36b3f3787ffeedfc3938ba6b3494640fa2d2c224837988253b4e"),
    "pi-wide": (0x480000, "1ca2bfaaee3a129f07f208f9be90392701b4f608d318a23f9d8fd9fc2c78823e"),
    "pi-combine": (0x480000, "9e64bf6a6015d16c3a8f4b79699cb5757332774bb4e947ddd44d62b80b27c45c"),
    "pi-crossing": (0x480000, "f3d64dd1c73d400fcb12d2a7663fa81d4d415d7e761b7893aa687481664d3504"),
    "pi-issue": (0x480000, "f2d24e7c897a2cbdd26917a0678df17e1a720b4562672e549af4d66f4092eab6"),
    "joint": (0x480000, "509c94fda4b8b102c2cebef79efeb7ab6dd18b8f99e66510b1a2c1ce9932cd1a"),
    "issue": (376832, "4ac9244af3ff15869fe0fec27f86863f77d0deaa9f2658db046c27864cab47e7"),
    "packet": (376832, "c929f096ef7e1e2cfad028916ba6ec266d0867e64d98e5646e6ef6659d13f802"),
    "idle": (131072, "8d6d74d3ca20ffa012089ba9bd24532344062bde789c68ae52cb19bc3cc5dc66"),
    "reduce": (540672, "6530bc988b9affaa2794a189794330ab93cc9999a9d86d878fdbee6c9e96a541"),
    "select": (262144, "30a3e8e5caf12cd5b3d9187032398ca16acc6b165631db916b26af7294eef76b"),
    "pi": (507904, "407aa1808636c81bc0427a2464083c9b12b4399a2e194fc4ec018952a86d27db"),
    "sd": (507904, "d6656a24958632b178a4ce98308fddf73df2c9971e39b035ef7adf79614012d6"),
    "padded": (540672, "df12f5bd2d2446b1fcec6d9c2ae630caf82577ff57b009cb5129b4004f12ab15"),
    "phase": (507904, "c047707be66f42a017fcb53295bbad0436e23ef16b1a07efcbd0d3eadcdf3d8d"),
    "cadence": (507904, "a08c24265470ef7fe6b386f257563f74e0a4e2f5d710ca0d8dd046b958c97bd5"),
    "break": (540672, "237badcfbd9b412bd217356a76a30b09b1f9f6c50a5b3c06773efb5784e82db7"),
    "mixed": (507904, "12fc6a8ef750d16680814981db26e20fc46931b929aa997f4637148f8733a0c0"),
    "consumer": (507904, "2f4d2bce41c50340ecfd8f2bd8a199005550a8e28cf02e87ef37ba61d519a7e8"),
    "volume": (507904, "7cfdf4a7315317612cd578e9781eb37ca73538ed24b6c99644de5e702f93079b"),
    "join": (507904, "c97e6ebacd448c919ea852f299689a4555a3219f1ce7a21b22cf3a49eca54608"),
    "anchor": (507904, "979ff87026ffdf8517c69557e9f1e79db4f6e09615f21963e392e08028d73134"),
    "dither": (507904, "e8ea3f0ae92f39abc6098564dd3a13deaa51cf463e2010a1a54ac92f69e87572"),
    "holdout": (507904, "7193d1a1005aba4488b4bbe9032560f10d04d074fefbcea6e248a512ff1bc906"),
    "engine": (507904, "de758b0ded17ae494b0c8e69c33f20ae69416be41463c9fa6c1c8532d9ffa428"),
    "pipe": (770048, "790351709b6413ccdd10d3d363dbeb739ecbc4755b530a760f1b5c790bfdc345"),
    "tuned": (770048, "3eddbc85a524ccaecfed7d3dcaf0d964aef7ca3436047206cec38b055c89dcb8"),
    "stream": (507904, "e675a88dbc86154a45d612331bc822a8cb8e28e833e5911425f41a1a91bd6fd7"),
    "dense": (0x14c000, "fce65b339b1dc349fb7f8830d41d01b6a9cd059206308e8815ecf4d69993a4f2"),
    "checkpoint": (0x14c000, "cd01578ea688b4219c7f82243e49d51c569f3ea237d686e01b70c032c0e72416"),
    "extent": (507904, "e34d35fdbb96a553defc2b690b7fadcb5aa4927d55e68b1ec585b355f9c98740"),
    "window": (507904, "7cb32afafa279c4c0d689e8404c9cc2fe454c34fa0f206b0f096e7b62c0fb5c1"),
    "sd-rsp": (507904, "454d7ba674775c54ee822a784ca71eb9caed1ba5bed9669fc72e64795b3a75d8"),
    "sd-look": (507904, "b4e0278c83e496f38916c0717dd8bbf2a7b3d3436b4e009e294f7d878bcb63bf"),
    "sd-watch": (507904, "24da7b48ba489b06f2740c578cf7125fa34a19c29c954a261d7d0042534292c6"),
    "sd-scan": (507904, "a1ac609147ff7b912770f33f845c3e695bd9037b6b6090a385939ee7819ffc2c"),
    "sd-retire": (507904, "1d583096ea990d329eaeedd36247005c6b67cbc3bbead7bcf83ce37eba9e66ef"),
    "sd-slice": (507904, "e6dddc9390ccfd71d966793c6a5833c435be4fe3fd591af1f5215b3a7cd1f864"),
    "sd-gated": (507904, "dabb6fda43ec55df102e2217e5ccfcaa8c47c35a8c48b0ac26ff8631606cec6f"),
    "sd-gated-watch": (507904, "5cbbb0d07d9cbcb1e25e347a74930e48c0023f636af060c434f3695853cdd457"),
    "sd-place": (507904, "6b8d783a1592d3fa8d427e756464478e07d42bd8390a3447d40da9eb21c07d11"),
    "sd-cross": (507904, "6693e41553e7668327720835ccd2a1817365b3bf9410d5a6238a310f9aa183e0"),
    "sd-factor": (507904, "0235ed86f2761cd3e22c322749ed4aadf1728f683ea0606b7b5e105699e576c3"),
    "sd-order": (507904, "43e46e13d448beb52222f4b893249de8d34ffbfdf45bc0307570922387333372"),
    "sd-gated-look": (507904, "51765a32cedf470c87cd351956470b3f34e08890236b89c82af5a1c2af36f23b"),
    "sd-gated-look-watch": (507904, "d96c1a2cbab97d29e842c97a655165402788019e2cd7aa3a160facbde6bd2f28"),
    "sd-tail-release": (507904, "aff8174d08d2fbfabc39fd63f4f2de88f17b97a70cb89e6c985e07d3c1bf2c04"),
    "sd-bridge": (507904, "009781cc8be9e52273eed379d3f120a368046abb4289b533cdd59e073fa04b70"),
    "sd-mid": (507904, "18c9177be4af199c5ee1cd223a625b7cac4708551eaa7e72727d81200f987435"),
    "sd-chain": (507904, "83379aab8719790162e6b14e6e03aa8f2130fec53e19b93f5366e1611e6053e8"),
    "sd-chain-watch": (507904, "556a1b3321c182fab6b40b49954c9a8eb715ca32cb311bac3ce4f8a56c4db704"),
    "sd-chain-slots": (507904, "185bc59792c36d2eb77bf852f18f774f0519fa5e85e2319f0fd3cd086d6ee7af"),
    "sd-restart": (507904, "439b3731519b3203a23dabc64325aa716d02b4a390a4fb30bd82fed6f64f8859"),
    "sd-phase": (507904, "7cf0d31d8591685eb5b4961ec4c6b60f656a66baffb9597e8b02b020946230ac"),
    "sd-phase-cross": (507904, "4aad39aa7849e4c765cb03942f231d413bfbea6e7e8651737a346c331cb81047"),
    "sd-phase-split": (507904, "22587d6d42ce48437e21fc239302b29c558d4e6bc2738837bf6320eededb4832"),
    "sd-phase-holdout": (507904, "8984a39174532755d528e3e466a26f6c25c9a69544b4f9f3836db2c936d2296b"),
    "sd-chain-length": (507904, "b9fccee76e3a05830925f294d363115bd1cc86a3b30900e5fb16d224f32e29f3"),
    "sd-chain-tile": (507904, "d34d302d99c14640aa9a24854fb5f83bd590d92abdf1c1fc3e6a6c40863f94e0"),
    "sd-chain-tile-watch": (507904, "854788193a15c6b8ce7f47f4fa9ac7d079c3b354dc8205f6748a4c3866bb0641"),
    "sd-chain-probe": (507904, "448c6f4da88ae83fbe4f081d11a3ee9c87897ff19bee594eac07527e6574d889"),
    "sd-chain-hot": (507904, "76e40e0d4c7cc7d27ec7803d6bea7110e1031e511d19adc6beddc198fb3674a1"),
    "sd-chain-partition": (507904, "9b35af3057f0c940a230ebc20bd3544694fa33c4961e1b69e52752cecc577558"),
    "sd-chain-phase": (507904, "8475c164869ec75b6570a281a338f148311881d39e378aeacbc6a9a1de050a63"),
    "sd-chain-distinct": (507904, "cfa16fbe1f16f78a2860ce04fbe7ee74c66f0ca369f083b066143421038be474"),
    "sd-chain-balance": (507904, "4da5613d9653b9dfbb2e24f617251a00089851ca979928a38179a43a2a1710b2"),
    "sd-chain-resident": (507904, "717109899468c8dac6476e81e8daf147df1739354ff9d44de7131028c963fbee"),
    "sd-chain-prefix": (507904, "7857de70c62b3989a35ccfab7216e3257ea1cee4e684c03cde66812e243783fd"),
    "sd-handoff": (7307264, "4bab3380855dd67c5b411815e1ac2f5ed596c992298cc4896be13f05c0b8eb97"),
    "sd-rank": (7307264, "8bd1e450cbc5718036fed698ad6f47e48f8c01e2fa25ecbedd79a4e379cb423d"),
    "sd-rank-watch": (7307264, "9a7b3c300e8e7054827c87124bf4c4d2fdb67c38d0e62b0b3d432a9e97f0c179"),
    "sd-depth": (7307264, "2dea7f504cccdc063990d94c8d7d8331da4e9e5664a4deeae18d62c7fe1d5327"),
    "sd-long": (7307264, "ac04c7cc4577d7411db348befd91f6a48c0bb7250bc87fafdf966b9ac08ec163"),
    "sd-choice": (7307264, "4309f8bb3bcc73bebf54bd1a8f06d36be1415b585070816cd1021234cf0b5f0a"),
    "sd-range": (7307264, "76b53ea08c7a90845211dc18eccdffefcae08fdb277e3a20902730b9087420bc"),
    "sd-table": (7307264, "ec03ef8831b53ad1fd577c030b7c177fb748e25ff7233acdfbef908969dc63c9"),
    "sd-chain-resident-watch": (507904, "46ead962d3354d8da1acb7fb3bd92411f946ab6e155f5ba0d36b4dc8e9a98d8d"),
    "sd-chain-all-hot": (507904, "50f80403aeeae014c60bf850cb78e8396a10efdce4218de640997949821e3097"),
    "sd-duo": (507904, "335d01d9e02158b0b2bf76e0b98007e92ee3ed18aeec7eee4dd537c2d80a71e9"),
    "sd-cache": (507904, "062525630b2098535511bbdc9222ef07ba67b2de4e798aede1bf206f09f0dd82"),
    "sd-live": (507904, "d9cdb04dab61036a288d5f35e7499f40ab9654bb659780141de960aefb0530f8"),
    "sd-resident": (507904, "19017621e6c1e9082ffe4c2cd55b521758eee076e60b68f6217d4e1932ae2728"),
    "checkpoint-text": (0x14c000, "83adaba33b21dadd693c90b0b3de4c9e9157f083e2a8eda8c2832709ff9faecd"),
    "period": (0x6e0000, "352680bfccac4252c2ca09336cabaca1c15ba0876e1e2ad19084e33ca0450f81"),
    "period-tile": (0x6e0000, "2735baf5a05a9196cc2fcb2be087f10d984927a651024a39dbdaea80de87fac9"),
    "period-tile-clear": (0x6e0000, "b363c5562e15e99eca9699bf56c382c2783fc200bd6bd95dd397ac927a4c80f5"),
    "period-tile-lean": (0x6e0000, "f4cb961f1df5970de1eb306e91ae070d3f5fa2223a14d1122c928b6230f05c37"),
    "period-resident": (0x6e0000, "95190d8dde81d73a8982cc08a6ab507c2f03257993e6a476f30a492ed470ac5d"),
    "full-head": (0x1968000, "b5f0f45f36671b6cb6863ceff271c3a639768e172e00410a3920fd004a308bc7"),
    "full-resident": (0x1968000, "22ce548df6968e79a7b183f9e4f851b62e63c56f5383b8668e402d0dee19a908"),
    "full-packet": (0x1968000, "042bdef760ba04d21ed4d370c365678ce84976826dbc697dac26ff304246dd6c"),
    "packet-retry": (0x1968000, "a8295f8abf1f019586ea94f97e92617823a22946f07c9f99c88020d64cf54870"),
    "packet-layout": (0x1968000, "a5659558cffe19167112c439c682c4813329e186c12dec4267f2193373c1a4f5"),
    "packet-path": (0x1968000, "2c14afd70daac286d8a56b1eab8e42432e6102f341291f24b330f9d2dfeefeb6"),
    "packet-scope": (0x1968000, "b44da75e28ff860efa6df47752421d341f0c03c50a19108a675d17ba24e91345"),
    "packet-fixed": (0x1968000, "f5da144400eb05272979f029e08ab5f385dd4f24910a8ffd5cb097900d82320b"),
    "pi-projection": (0x1968000, "c4ae9a2665fc9262c4b168fc68dd35be7ffcebc30424de692e0d1536d9d46b73"),
    "pi-scatter": (0x1968000, "225dc66009e2e1939c0cf5b73bb0405e8cfd7afff2c30b8e0d69b7d8bcf5a412"),
    "head-sd": (0x6e0000, "1dcf7071155d3a7953c58fec9359384177a889518da0e070e8ae4523264a6cb5"),
    "head-banks": (0x6e0000, "c106e76842b7974637fdafafd0023466ae75be5eebd3b7f462d823e54883a591"),
    "pi-window": (0x6e0000, "f30b1690a291e2b9864fad8088f90db2e3d503129c3a8582bcc9449d7009ec5e"),
    "pi-vi": (0x6e0000, "720ae93ea3cd04963f7955797dbf515b3870a3d5cf74f2422dbce85a34b7d60b"),
    "pi-origin": (0x6e0000, "d6c17eca8f160896236928d80f0b15bdedf203d2fc68e609ba5cb44e1ddc0ed0"),
    "pi-far": (0x6e0000, "59b0b99960f616ff2882c9e964f6c4cce36cadab85f717da0464b5852edb3c65"),
    "pi-feedback": (0x6e0000, "eb10cc5322ad700fc9aec812e1071fdd26866a670667fc012255bc3b58e7ab58"),
    "pi-priced": (0x6e0000, "c2d2277a4a5f5005326809df1c331c923b3ed0550766f734228019279e54bb2d"),
    "pace": (507904, "e4c733c144aa22fb96d95fb029d76361ef70b3a4fa0fa57f9812ea43fe3eade4"),
}
# SC64 USB interface and config IDs (SummerCart64 docs/03 and docs/04).
# Direct ROM, 256-kbit SRAM, no ROM shadow or extension. Compare only.
CONFIG = {2: 0, 5: 3, 6: 3, 14: 0}
SAVE_REGION = (0x03FE0000, 32768)
PI_ROM_BASE = 0x10000000
FILL_LIMIT = SAVE_REGION[0]  # Keep the ROM shadow/save window out of bounds.
SD_SECTOR_BYTES = 512
SD_READ_CHUNK = 256  # One firmware DMA batch, with one data timeout.
PING, HALT, REBOOT = 0xFF000000, 0xFF000001, 0xFF000002
# The padded 250-band fixture ends at 0x1968000, below the linked USB buffer at
# 0x03800000. Every upload still requires its registered size and digest.
ROM_LIMIT = max(length for length, _ in IMAGES.values())
# A generic image is not registered, so only the USB buffer bounds it.
# ROM_LIMIT stays separate: reuse marks must start above it.
GENERIC_ROM_LIMIT = 0x03800000
# Both observed partial responses stopped on 510-byte boundaries (7 and
# 1 packets). Fit the 8-byte CMP header and aligned data in one packet.
READ_CHUNK = 496
TRACE_PAGE = (0x05002000, 2048)  # SD and PI records of the trimmed cartridge image
WIRE_BYTES_PER_SECOND = 7000
TEXT_LIMIT = 4 * 1024 * 1024
# 12 cases, 32,768 events each. The additional slab stores up to 28,672
# HEADs per case. Budget 144 bytes per printed row plus the ordinary log.
RANGE_TEXT_LIMIT = TEXT_LIMIT + 12 * 32768 * 144


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def digest(data):
    # A byte stream has no catalog identity. Hash the supplied bytes directly
    # so a stalled catalog cannot block a device handback.
    output = subprocess.run(["zhash", "--no-catalog", "-"], input=data, capture_output=True,
                            timeout=60, check=True).stdout.split()
    if not output or not re.fullmatch(b"[a-f0-9]{64}", output[0]):
        raise ValueError("invalid zhash output")
    return output[0].decode("ascii")


def rom_limit(fixture):
    return GENERIC_ROM_LIMIT if fixture == "generic-plain" else ROM_LIMIT


def load_image(fixture, path):
    length, wanted = IMAGES[fixture]
    if path.stat().st_size != length or not 0 < length <= rom_limit(fixture):
        raise ValueError("wrong ROM length")
    image = path.read_bytes()
    if len(image) != length or digest(image) != wanted:
        raise ValueError("wrong ROM bytes")
    if fixture not in ("idle", "generic-plain") and (b"T64STATUS1" not in image or b"T64WORK1" not in image):
        raise ValueError("missing workload status marker")
    return image


DECISION_FIXTURES = frozenset(("tinybrain-joint-decision-single", "tinybrain-joint-decision-two", "tinybrain-joint-decision-domain-280", "tinybrain-joint-decision-domain-700", "tinybrain-joint-whole-v6", "tinybrain-joint-whole-v6-cold", "tinybrain-joint-whole-v6-strict", "tinybrain-joint-whole-v6-split", "tinybrain-joint-whole-v6-rebound", "tinybrain-joint-whole-v6-observed", "tinybrain-joint-whole-v6-lookahead", "tinybrain-joint-whole-v6-qi", "tinybrain-joint-whole-v6-sd", "tinybrain-joint-whole-v6-both", "tinybrain-joint-whole-v6-cost", "tinybrain-joint-whole-v6-controller-cost", "tinybrain-joint-whole-v6-controller-pair", "tinybrain-joint-whole-v6-bank2", "tinybrain-joint-whole-v6-bank3", "tinybrain-joint-whole-v6-q6sched", "tinybrain-joint-whole-v6-phase800", "tinybrain-joint-whole-v6-sdwait", "tinybrain-joint-whole-v6-q6equal", "tinybrain-joint-whole-v6-imem-dma", "tinybrain-joint-whole-v6-imem-pair", "tinybrain-joint-whole-v6-full-pair", "tinybrain-joint-whole-v6-token-control", "tinybrain-joint-whole-v6-token-rebind", "tinybrain-joint-whole-v6-token-matrixctl", "tinybrain-joint-whole-v6-token-matrix", "tinybrain-joint-whole-v6-token-voctl", "tinybrain-joint-whole-v6-token-vo", "tinybrain-joint-whole-v6-token-bankctl", "tinybrain-joint-whole-v6-token-bank", "tinybrain-joint-whole-v6-token-fourctl", "tinybrain-joint-whole-v6-token-four", "tinybrain-joint-whole-v6-token-vo-b10", "tinybrain-joint-whole-v6-token-vo-b10-off", "tinybrain-joint-whole-v6-token-vo-off", "tinybrain-joint-whole-v6-token-sdctl", "tinybrain-joint-whole-v6-token-sdplan", "tinybrain-joint-whole-v6-token-partial", "tinybrain-joint-whole-v6-token-costctl", "tinybrain-joint-whole-v6-token-costpartial", "tinybrain-joint-whole-v6-q4w", "tinybrain-joint-whole-v6-qi-pair", "tinybrain-joint-whole-v6-events", "tinybrain-joint-whole-v6-events-wide", "tinybrain-joint-whole-v6-q6d", "tinybrain-joint-whole-v6-q6d-control", "tinybrain-joint-whole-v6-q6d-events", "tinybrain-joint-whole-v6-q6d-control-events", "tinybrain-joint-whole-v6-queue4", "tinybrain-joint-whole-v6-queue8", "tinybrain-joint-whole-v6-queuepair4", "tinybrain-joint-whole-v6-queuepair8", "tinybrain-joint-whole-v6-q6dqueue4", "tinybrain-joint-whole-v6-q6dqueue8", "tinybrain-joint-whole-v6-b10-retain32", "tinybrain-joint-whole-v6-b10-retain48", "tinybrain-joint-whole-v6-b10-common32", "tinybrain-joint-whole-v6-b10-common48", "tinybrain-joint-whole-v6-q6dt4-base", "tinybrain-joint-whole-v6-q6dt4-attn", "tinybrain-joint-whole-v6-q6dt4-expert", "tinybrain-joint-whole-v6-q6dt4-both", "tinybrain-joint-whole-v6-q6dv-a", "tinybrain-joint-whole-v6-q6dv-b", "tinybrain-joint-whole-v6-q6dv-c", "tinybrain-joint-whole-v6-q6dvc-base", "tinybrain-joint-whole-v6-q6dvc-both", "tinybrain-joint-whole-v6-choosev-full", "tinybrain-joint-whole-v6-choosev-limited", "tinybrain-joint-whole-v6-choosev-arenaf", "tinybrain-joint-whole-v6-choosev-arenap", "tinybrain-joint-whole-v6-b18-common32", "tinybrain-joint-whole-v6-b18-common48", "tinybrain-joint-whole-v6-q6dt5x8", "tinybrain-joint-whole-v6-q6dt5x16", "tinybrain-joint-whole-v6-q6dshift0", "tinybrain-joint-whole-v6-q6dshift128", "tinybrain-router-choice-b10-cpu", "tinybrain-router-choice-b10-selected", "tinybrain-q6d-apcpu", "tinybrain-q6d-aprsp", "tinybrain-router-choice-fold-cpu", "tinybrain-router-choice-fold-selected", "tinybrain-router-prep-profile", "tinybrain-router-prep-make", "tinybrain-router-prep-dual", "tinybrain-router-prep-attn6", "tinybrain-router-prep-pack6", "tinybrain-sw-placement-conflict2", "tinybrain-sw-placement-clear2", "tinybrain-router-prep-copy", "tinybrain-router-prep-view", "tinybrain-router-prep-view-dual", "tinybrain-router-ordinary-view", "tinybrain-router-ordinary-copy", "tinybrain-router-b18-conflict", "tinybrain-router-b18-clear", "tinybrain-router-b18-hold460", "tinybrain-router-b18-loop340", "tinybrain-router-b18-loop440", "tinybrain-router-b18-empty540", "tinybrain-router-b18-early0", "tinybrain-router-b18-early800", "tinybrain-router-b18-rh048", "tinybrain-router-b18-rh108", "tinybrain-router-prep-cross-off", "tinybrain-router-prep-cross", "tinybrain-router-prep-op6", "tinybrain-router-q6h-ordinary", "tinybrain-router-q6h-resident", "tinybrain-router-b18-jv000", "tinybrain-joint-whole-v6-q6d-b42-head", "tinybrain-joint-whole-v6-q6d-b42-clock", "tinybrain-joint-whole-v6-q6d-b42", "tinybrain-joint-whole-v6-q6d-b50", "tinybrain-joint-whole-v6-q6d-b50-serial-head", "tinybrain-joint-whole-v6-q6d-b50-dense-view", "tinybrain-joint-whole-v6-q6d-b50-dense-keep", "tinybrain-joint-whole-v6-q6d-b42-probe", "tinybrain-router-b18-serial700", "tinybrain-router-b18-serial0", "tinybrain-router-prep-view-down", "tinybrain-router-prep-view-down-cpu", "tinybrain-router-first-down", "tinybrain-router-first-down-cpu", "tinybrain-router-gate-shadow", "tinybrain-router-gate-cpu", "tinybrain-router-gate-rsp", "tinybrain-router-prep-pi6", "tinybrain-router-prep-cpu", "tinybrain-router-prep-selected", "tinybrain-router-choice-b18-cpu", "tinybrain-router-choice-b18-selected", "tinybrain-qw-handoff-700", "tinybrain-qw-handoff-zero", "tinybrain-router-choice-b10-auto", "tinybrain-router-b10-view", "tinybrain-router-b10-copy", "tinybrain-router-b10-conflict", "tinybrain-router-b10-clear", "tinybrain-router-b10-prior32", "tinybrain-router-b10-prior33", "tinybrain-router-prefill-control", "tinybrain-router-prefill-active", "tinybrain-joint-whole-v6-q6dfull4", "tinybrain-joint-whole-v6-q6dfull8", "tinybrain-joint-whole-v6-q6dqueue4-events", "tinybrain-joint-whole-v6-q6dqueue8-events", "tinybrain-joint-whole-v6-q6dfold27-four", "tinybrain-joint-whole-v6-q6dfold27-eight", "tinybrain-joint-whole-v6-prompt33-first1", "tinybrain-joint-whole-v6-prompt33-first32", "tinybrain-joint-whole-v6-prompt33-word1", "tinybrain-prompt33-ready16", "tinybrain-prompt33-ready32", "tinybrain-prompt33-totals16", "tinybrain-prompt33-totals32", "tinybrain-joint-whole-v6-prompt33-word16", "tinybrain-joint-whole-v6-prompt33-word32", "tinybrain-joint-whole-v6-q4wqueue4-events", "tinybrain-joint-whole-v6-q4wqueue8-events"))

DECISION_FIXTURES |= logs.PLAIN_GUESTS.keys()


def verify_log(fixture, data, *, rom_zhash=None, **kwargs):
    if fixture in DECISION_FIXTURES:
        if not rom_zhash:
            raise ValueError("decision log requires a verified ROM digest")
        return logs.verify(fixture, data, rom_zhash=rom_zhash, **kwargs)
    return logs.verify(fixture, data, **kwargs)


class CaptureReads:
    """Observe reads in the streamed runner, leaving the Mac's serial driver intact."""

    _read_tail = None

    def trace_capture_reads(self):
        # Keep only sizes and arrival times, never packet contents.
        self._read_tail = deque(maxlen=64)
        self._read_total = 0

    def capture_timeout_info(self):
        buf = self._rxbuf
        expected = None
        if len(buf) >= 8 and buf[:3] in (b"CMP", b"ERR", b"PKT"):
            expected = 8 + int.from_bytes(buf[4:8], "big")
        return dict(monotonic_ns=time.monotonic_ns(), total_bytes=self._read_total,
                    buffered_bytes=len(buf), expected_frame_bytes=expected,
                    reads_ns_bytes=list(self._read_tail))

    def _read_into_buffer(self, deadline):
        before = len(self._rxbuf)
        super()._read_into_buffer(deadline)
        size = len(self._rxbuf) - before
        if size and self._read_tail is not None:
            self._read_total += size
            self._read_tail.append((time.monotonic_ns(), size))


class Wire:
    """One admitted RawSC64Serial link including boot, text and readback."""

    def __init__(self, link, output, fixture=None):
        self.link = link
        self.output = output
        self.rom_limit = rom_limit(fixture)
        self.text_limit = RANGE_TEXT_LIMIT if fixture in ("sd-range", "sd-table") else TEXT_LIMIT
        self.listening = False
        self.text = bytearray()
        self.other_packets = 0
        self.debug_types = {}
        self.trace = None  # open file: poll the cartridge's record page during the run

    def debug(self, body):
        if len(body) < 4 or int.from_bytes(body[1:4], "big") != len(body) - 4:
            raise ValueError("invalid SC64 debug length")
        if body[0] != 1:  # Binary, header, screenshot and heartbeat are not log lines.
            self.other_packets += 1
            key = f"{body[0]}:{len(body)-4}"
            self.debug_types[key] = self.debug_types.get(key, 0) + 1
            return
        chunk = body[4:]
        self.output.write(chunk)
        self.output.flush()
        if not self.listening:
            raise ValueError("unexpected text before warm boot")
        previous = len(self.text)
        self.text.extend(chunk)
        # The checksum guest can emit eight cases with 512 empty HEAD
        # observations each, plus payload, publication and phase records.
        if len(self.text) > self.text_limit:
            raise ValueError("unexpected USB text volume")
        if any(self.text.find(marker.encode(), max(0, previous - len(marker))) >= 0
               for marker in logs.FAULTS):
            raise ValueError("guest crash or restart")

    def frame(self, deadline, *, sd_command=False):
        if time.monotonic() >= deadline:
            raise TimeoutError("USB deadline")
        kind, code, body = self.link._frame(deadline)
        if kind == b"PKT" and code == b"U":
            self.debug(body)
        elif kind == b"PKT" and code == b"G":
            pass  # Data-flushed notification
        elif (kind == b"CMP" or (kind == b"PKT" and code == b"X")
              or (sd_command and kind == b"ERR" and code in (b"i", b"s"))):
            return kind, code, body
        else:
            # Do not serialize save packets or include their contents in errors.
            raise ValueError(f"unexpected SC64 frame {kind!r}/{code!r}")
        return None

    def exchange(self, code, arg=0, size=0, *, image=None, header=None, sector=None):
        # Only volatile SDRAM uploads and read-only SD operations are admitted.
        payload = b""
        if image is not None:
            if (code != b"M" or arg or not 0 < size == len(image) <= self.rom_limit
                    or header is not None or sector is not None):
                raise ValueError("invalid ROM window")
            payload = image
        elif header is not None:
            if (code != b"M" or arg <= 0 or arg % 2 or not 0 < size == len(header)
                    or arg + size > FILL_LIMIT or sector is not None):
                raise ValueError("invalid fill header window")
            payload = header
        elif code == b"i":
            if arg != 0 or size not in (0, 1) or sector is not None:
                raise ValueError("only SD init and deinit are supported")
        elif code == b"s":
            if (type(sector) is not int or not 0 <= sector < sector + size <= 2**32
                    or not 0 < size <= SD_READ_CHUNK or arg <= 0 or arg % 2
                    or arg + size * SD_SECTOR_BYTES > FILL_LIMIT):
                raise ValueError("invalid SD read window")
            payload = struct.pack(">I", sector)
        elif sector is not None or code not in (b"v", b"V", b"c", b"m", b"X", b"?"):
            raise ValueError("unsupported SC64 request")
        command = b"CMD" + code + struct.pack(">II", arg, size)
        sd_command = code in (b"i", b"s")
        # The serial fallback has taken 18.9 s per 180 KB on the console
        # host. Allow a complete image transfer without extending AUX waits.
        timeout = self.link.timeout
        try:
            if code in (b"m", b"M"):
                self.link.timeout = max(timeout, 5 + size / WIRE_BYTES_PER_SECOND)
            if sd_command:
                self.link.timeout = max(timeout, 10)  # Firmware allows 5 s for data.
            self.link._write_all(command + payload)
            deadline = time.monotonic() + self.link.timeout
        finally:
            self.link.timeout = timeout
        reply = None
        echo = code != b"X"
        while reply is None or not echo:
            frame = self.frame(deadline, sd_command=True) if sd_command else self.frame(deadline)
            if not frame:
                continue
            kind, tag, body = frame
            if tag != code:
                raise ValueError("unexpected SC64 response")
            if sd_command:
                expected = 8 if code == b"i" else 4
                if len(body) != expected:
                    raise ValueError(f"wrong reply length for {code!r}")
                result = int.from_bytes(body[:4], "big")
                if kind == b"ERR" or result:
                    hint = " (card held by N64; use a resident that released SD)" if result == 30 else ""
                    raise ValueError(f"SC64 {code.decode()} SD error {result}{hint}")
                return body
            if kind == b"CMP" and reply is None:
                reply = body
            elif not echo and kind == b"PKT" and body == struct.pack(">I", arg):
                echo = True
            else:
                raise ValueError("missing or incorrect AUX echo")
        length = {b"v": 4, b"V": 8, b"c": 4, b"m": size, b"?": 8}.get(code, 0)
        if len(reply) != length:
            raise ValueError(f"wrong reply length for {code!r}")
        return reply

    def read_range(self, base, length):
        """Bound each USB response independently, with no retry on timeout."""
        data = bytearray()
        while len(data) < length:
            pos = base + len(data)
            size = min(READ_CHUNK, length - len(data))
            try:
                data.extend(self.exchange(b"m", pos, size))
            except TimeoutError as exc:
                buf = getattr(self.link, "_rxbuf", b"")
                # Disclose framing only. Never include any SRAM bytes.
                header = buf[:8] == b"CMPm" + struct.pack(">I", size)
                raise TimeoutError(f"read at {pos:#x}, {size} B, {len(buf)} B buffered, "
                                   f"matching header={header}") from exc
        return bytes(data)

    def state(self):
        config = {key: int.from_bytes(self.exchange(b"c", key), "big") for key in CONFIG}
        if config != CONFIG:
            raise ValueError(f"unexpected configuration {config}")
        # No snapshot file. Retain only the digest of the enabled SRAM bytes.
        return digest(self.read_range(*SAVE_REGION))

    def result(self, fixture, deadline, *, rom_zhash=None):
        terminals = tuple(t.encode() for t in logs.terminals(fixture))
        joint_tag = logs.JOINT_FRESH_AUX_TAGS.get(fixture)
        plain = logs.PLAIN_GUESTS.get(fixture)
        if plain:
            ready = f"{plain[0]},READY,aux={plain[0].encode().hex()}".encode()
            aux = int.from_bytes(plain[0].encode(), "big")
        elif fixture == "tinybrain-sd-gap":
            ready = b"TBZG,READY,aux=54425a47"
            aux = 0x54425a47
        elif fixture == "tinybrain-sd-bands":
            ready = b"TBZB,READY,aux=54425a42"
            aux = 0x54425a42
        elif fixture == "tinybrain-sd-lean":
            ready = b"TBZN,READY,aux=54425a4e"
            aux = 0x54425a4e
        elif fixture == "tinybrain-sd-fresh":
            ready = b"TBZF,READY,aux=54425a46"
            aux = 0x54425a46
        elif fixture == "tinybrain-sd-edges":
            ready = b"TBZE,READY,aux=54425a45"
            aux = 0x54425a45
        elif fixture == "tinybrain-sd-sizes":
            ready = b"TBZS,READY,aux=54425a53"
            aux = 0x54425a53
        elif fixture == "tinybrain-sd-concurrent":
            ready = b"TBZC,READY,aux=54425a43"
            aux = 0x54425a43
        elif fixture in ("tinybrain-joint-whole-v6-split", "tinybrain-joint-whole-v6-rebound", "tinybrain-joint-whole-v6-observed", "tinybrain-joint-whole-v6-lookahead", "tinybrain-joint-whole-v6-qi", "tinybrain-joint-whole-v6-sd", "tinybrain-joint-whole-v6-both", "tinybrain-joint-whole-v6-cost", "tinybrain-joint-whole-v6-controller-cost", "tinybrain-joint-whole-v6-controller-pair", "tinybrain-joint-whole-v6-bank2", "tinybrain-joint-whole-v6-bank3", "tinybrain-joint-whole-v6-q6sched", "tinybrain-joint-whole-v6-phase800", "tinybrain-joint-whole-v6-sdwait", "tinybrain-joint-whole-v6-q6equal", "tinybrain-joint-whole-v6-imem-dma", "tinybrain-joint-whole-v6-imem-pair", "tinybrain-joint-whole-v6-full-pair", "tinybrain-joint-whole-v6-token-control", "tinybrain-joint-whole-v6-token-rebind", "tinybrain-joint-whole-v6-token-matrixctl", "tinybrain-joint-whole-v6-token-matrix", "tinybrain-joint-whole-v6-token-voctl", "tinybrain-joint-whole-v6-token-vo", "tinybrain-joint-whole-v6-token-bankctl", "tinybrain-joint-whole-v6-token-bank", "tinybrain-joint-whole-v6-token-fourctl", "tinybrain-joint-whole-v6-token-four", "tinybrain-joint-whole-v6-token-vo-b10", "tinybrain-joint-whole-v6-token-vo-b10-off", "tinybrain-joint-whole-v6-token-vo-off", "tinybrain-joint-whole-v6-token-sdctl", "tinybrain-joint-whole-v6-token-sdplan", "tinybrain-joint-whole-v6-token-partial", "tinybrain-joint-whole-v6-token-costctl", "tinybrain-joint-whole-v6-token-costpartial", "tinybrain-joint-whole-v6-q4w", "tinybrain-joint-whole-v6-qi-pair", "tinybrain-joint-whole-v6-events", "tinybrain-joint-whole-v6-events-wide", "tinybrain-joint-whole-v6-q6d", "tinybrain-joint-whole-v6-q6d-control", "tinybrain-joint-whole-v6-q6d-events", "tinybrain-joint-whole-v6-q6d-control-events", "tinybrain-joint-whole-v6-queue4", "tinybrain-joint-whole-v6-queue8", "tinybrain-joint-whole-v6-queuepair4", "tinybrain-joint-whole-v6-queuepair8", "tinybrain-joint-whole-v6-q6dqueue4", "tinybrain-joint-whole-v6-q6dqueue8", "tinybrain-joint-whole-v6-b10-retain32", "tinybrain-joint-whole-v6-b10-retain48", "tinybrain-joint-whole-v6-b10-common32", "tinybrain-joint-whole-v6-b10-common48", "tinybrain-joint-whole-v6-q6dt4-base", "tinybrain-joint-whole-v6-q6dt4-attn", "tinybrain-joint-whole-v6-q6dt4-expert", "tinybrain-joint-whole-v6-q6dt4-both", "tinybrain-joint-whole-v6-q6dv-a", "tinybrain-joint-whole-v6-q6dv-b", "tinybrain-joint-whole-v6-q6dv-c", "tinybrain-joint-whole-v6-q6dvc-base", "tinybrain-joint-whole-v6-q6dvc-both", "tinybrain-joint-whole-v6-choosev-full", "tinybrain-joint-whole-v6-choosev-limited", "tinybrain-joint-whole-v6-choosev-arenaf", "tinybrain-joint-whole-v6-choosev-arenap", "tinybrain-joint-whole-v6-b18-common32", "tinybrain-joint-whole-v6-b18-common48", "tinybrain-joint-whole-v6-q6dt5x8", "tinybrain-joint-whole-v6-q6dt5x16", "tinybrain-joint-whole-v6-q6dshift0", "tinybrain-joint-whole-v6-q6dshift128", "tinybrain-router-choice-b10-cpu", "tinybrain-router-choice-b10-selected", "tinybrain-q6d-apcpu", "tinybrain-q6d-aprsp", "tinybrain-router-choice-fold-cpu", "tinybrain-router-choice-fold-selected", "tinybrain-router-prep-profile", "tinybrain-router-prep-make", "tinybrain-router-prep-dual", "tinybrain-router-prep-attn6", "tinybrain-router-prep-pack6", "tinybrain-sw-placement-conflict2", "tinybrain-sw-placement-clear2", "tinybrain-router-prep-copy", "tinybrain-router-prep-view", "tinybrain-router-prep-view-dual", "tinybrain-router-ordinary-view", "tinybrain-router-ordinary-copy", "tinybrain-router-b18-conflict", "tinybrain-router-b18-clear", "tinybrain-router-b18-hold460", "tinybrain-router-b18-loop340", "tinybrain-router-b18-loop440", "tinybrain-router-b18-empty540", "tinybrain-router-b18-early0", "tinybrain-router-b18-early800", "tinybrain-router-b18-rh048", "tinybrain-router-b18-rh108", "tinybrain-router-prep-cross-off", "tinybrain-router-prep-cross", "tinybrain-router-prep-op6", "tinybrain-router-q6h-ordinary", "tinybrain-router-q6h-resident", "tinybrain-router-b18-jv000", "tinybrain-joint-whole-v6-q6d-b42-head", "tinybrain-joint-whole-v6-q6d-b42-clock", "tinybrain-joint-whole-v6-q6d-b42", "tinybrain-joint-whole-v6-q6d-b50", "tinybrain-joint-whole-v6-q6d-b50-serial-head", "tinybrain-joint-whole-v6-q6d-b50-dense-view", "tinybrain-joint-whole-v6-q6d-b50-dense-keep", "tinybrain-joint-whole-v6-q6d-b42-probe", "tinybrain-router-b18-serial700", "tinybrain-router-b18-serial0", "tinybrain-router-prep-view-down", "tinybrain-router-prep-view-down-cpu", "tinybrain-router-first-down", "tinybrain-router-first-down-cpu", "tinybrain-router-gate-shadow", "tinybrain-router-gate-cpu", "tinybrain-router-gate-rsp", "tinybrain-router-prep-pi6", "tinybrain-router-prep-cpu", "tinybrain-router-prep-selected", "tinybrain-router-choice-b18-cpu", "tinybrain-router-choice-b18-selected", "tinybrain-qw-handoff-700", "tinybrain-qw-handoff-zero", "tinybrain-router-choice-b10-auto", "tinybrain-router-b10-view", "tinybrain-router-b10-copy", "tinybrain-router-b10-conflict", "tinybrain-router-b10-clear", "tinybrain-router-b10-prior32", "tinybrain-router-b10-prior33", "tinybrain-router-prefill-control", "tinybrain-router-prefill-active", "tinybrain-joint-whole-v6-q6dfull4", "tinybrain-joint-whole-v6-q6dfull8", "tinybrain-joint-whole-v6-q6dqueue4-events", "tinybrain-joint-whole-v6-q6dqueue8-events", "tinybrain-joint-whole-v6-q6dfold27-four", "tinybrain-joint-whole-v6-q6dfold27-eight", "tinybrain-joint-whole-v6-prompt33-first1", "tinybrain-joint-whole-v6-prompt33-first32", "tinybrain-joint-whole-v6-prompt33-word1", "tinybrain-prompt33-ready16", "tinybrain-prompt33-ready32", "tinybrain-prompt33-totals16", "tinybrain-prompt33-totals32", "tinybrain-joint-whole-v6-prompt33-word16", "tinybrain-joint-whole-v6-prompt33-word32", "tinybrain-joint-whole-v6-q4wqueue4-events", "tinybrain-joint-whole-v6-q4wqueue8-events"):
            ready = b"TBDS,READY,aux=54424453"
            aux = 0x54424453
        elif fixture in DECISION_FIXTURES:
            ready = b"TBDL,READY,aux=5442444c"
            aux = 0x5442444c
        elif joint_tag:
            ready = f"{joint_tag},READY,aux={joint_tag.encode().hex()}".encode()
            aux = int.from_bytes(joint_tag.encode(), "big")
        else:
            ring_tag = logs.JOINT_RING_TAGS.get(fixture)
            ready = f"{ring_tag},READY,aux=54425257".encode() if ring_tag else None
            aux = 0x54425257
        aux_sent = False
        # A list run emits thousands of debug packets. Scan only newly
        # completed lines until END, then validate the whole stream once.
        offset = 0
        while True:
            while (end := self.text.find(b"\n", offset)) != -1:
                row = self.text[offset:end].lstrip(b"\0").rstrip(b"\r")
                offset = end + 1
                if fixture == "generic-plain" and row.startswith(logs.GENERIC_PREFIX.encode()):
                    return verify_log(fixture, self.text, rom_zhash=rom_zhash)
                if row == ready:
                    if aux_sent:
                        raise ValueError("duplicate ring READY")
                    aux_sent = True
                    self.exchange(b"X", aux)
                    continue
                if plain and row not in terminals and row.startswith(
                        (plain[0].encode() + b",END,", plain[0].encode() + b",FAIL,")):
                    raise ValueError("unsuccessful guest terminal: " + row.decode(errors="replace"))
                if row in terminals:
                    return verify_log(fixture, self.text, rom_zhash=rom_zhash)
                if fixture in DECISION_FIXTURES and row.startswith(b"TBDL,END,"):
                    return verify_log(fixture, self.text, rom_zhash=rom_zhash)
                if fixture in DECISION_FIXTURES and row.startswith(b"TBDL,FAIL,"):
                    raise ValueError("unsuccessful decision guest terminal")
                if fixture in ("tinybrain-joint-whole-v6-split", "tinybrain-joint-whole-v6-rebound", "tinybrain-joint-whole-v6-observed", "tinybrain-joint-whole-v6-lookahead", "tinybrain-joint-whole-v6-qi", "tinybrain-joint-whole-v6-sd", "tinybrain-joint-whole-v6-both", "tinybrain-joint-whole-v6-cost", "tinybrain-joint-whole-v6-controller-cost", "tinybrain-joint-whole-v6-controller-pair", "tinybrain-joint-whole-v6-bank2", "tinybrain-joint-whole-v6-bank3", "tinybrain-joint-whole-v6-q6sched", "tinybrain-joint-whole-v6-phase800", "tinybrain-joint-whole-v6-sdwait", "tinybrain-joint-whole-v6-q6equal", "tinybrain-joint-whole-v6-imem-dma", "tinybrain-joint-whole-v6-imem-pair", "tinybrain-joint-whole-v6-full-pair", "tinybrain-joint-whole-v6-token-control", "tinybrain-joint-whole-v6-token-rebind", "tinybrain-joint-whole-v6-token-matrixctl", "tinybrain-joint-whole-v6-token-matrix", "tinybrain-joint-whole-v6-token-voctl", "tinybrain-joint-whole-v6-token-vo", "tinybrain-joint-whole-v6-token-bankctl", "tinybrain-joint-whole-v6-token-bank", "tinybrain-joint-whole-v6-token-fourctl", "tinybrain-joint-whole-v6-token-four", "tinybrain-joint-whole-v6-token-vo-b10", "tinybrain-joint-whole-v6-token-vo-b10-off", "tinybrain-joint-whole-v6-token-vo-off", "tinybrain-joint-whole-v6-token-sdctl", "tinybrain-joint-whole-v6-token-sdplan", "tinybrain-joint-whole-v6-token-partial", "tinybrain-joint-whole-v6-token-costctl", "tinybrain-joint-whole-v6-token-costpartial", "tinybrain-joint-whole-v6-q4w", "tinybrain-joint-whole-v6-qi-pair", "tinybrain-joint-whole-v6-events", "tinybrain-joint-whole-v6-events-wide", "tinybrain-joint-whole-v6-q6d", "tinybrain-joint-whole-v6-q6d-control", "tinybrain-joint-whole-v6-q6d-events", "tinybrain-joint-whole-v6-q6d-control-events", "tinybrain-joint-whole-v6-queue4", "tinybrain-joint-whole-v6-queue8", "tinybrain-joint-whole-v6-queuepair4", "tinybrain-joint-whole-v6-queuepair8", "tinybrain-joint-whole-v6-q6dqueue4", "tinybrain-joint-whole-v6-q6dqueue8", "tinybrain-joint-whole-v6-b10-retain32", "tinybrain-joint-whole-v6-b10-retain48", "tinybrain-joint-whole-v6-b10-common32", "tinybrain-joint-whole-v6-b10-common48", "tinybrain-joint-whole-v6-q6dt4-base", "tinybrain-joint-whole-v6-q6dt4-attn", "tinybrain-joint-whole-v6-q6dt4-expert", "tinybrain-joint-whole-v6-q6dt4-both", "tinybrain-joint-whole-v6-q6dv-a", "tinybrain-joint-whole-v6-q6dv-b", "tinybrain-joint-whole-v6-q6dv-c", "tinybrain-joint-whole-v6-q6dvc-base", "tinybrain-joint-whole-v6-q6dvc-both", "tinybrain-joint-whole-v6-choosev-full", "tinybrain-joint-whole-v6-choosev-limited", "tinybrain-joint-whole-v6-choosev-arenaf", "tinybrain-joint-whole-v6-choosev-arenap", "tinybrain-joint-whole-v6-b18-common32", "tinybrain-joint-whole-v6-b18-common48", "tinybrain-joint-whole-v6-q6dt5x8", "tinybrain-joint-whole-v6-q6dt5x16", "tinybrain-joint-whole-v6-q6dshift0", "tinybrain-joint-whole-v6-q6dshift128", "tinybrain-router-choice-b10-cpu", "tinybrain-router-choice-b10-selected", "tinybrain-q6d-apcpu", "tinybrain-q6d-aprsp", "tinybrain-router-choice-fold-cpu", "tinybrain-router-choice-fold-selected", "tinybrain-router-prep-profile", "tinybrain-router-prep-make", "tinybrain-router-prep-dual", "tinybrain-router-prep-attn6", "tinybrain-router-prep-pack6", "tinybrain-sw-placement-conflict2", "tinybrain-sw-placement-clear2", "tinybrain-router-prep-copy", "tinybrain-router-prep-view", "tinybrain-router-prep-view-dual", "tinybrain-router-ordinary-view", "tinybrain-router-ordinary-copy", "tinybrain-router-b18-conflict", "tinybrain-router-b18-clear", "tinybrain-router-b18-hold460", "tinybrain-router-b18-loop340", "tinybrain-router-b18-loop440", "tinybrain-router-b18-empty540", "tinybrain-router-b18-early0", "tinybrain-router-b18-early800", "tinybrain-router-b18-rh048", "tinybrain-router-b18-rh108", "tinybrain-router-prep-cross-off", "tinybrain-router-prep-cross", "tinybrain-router-prep-op6", "tinybrain-router-q6h-ordinary", "tinybrain-router-q6h-resident", "tinybrain-router-b18-jv000", "tinybrain-joint-whole-v6-q6d-b42-head", "tinybrain-joint-whole-v6-q6d-b42-clock", "tinybrain-joint-whole-v6-q6d-b42", "tinybrain-joint-whole-v6-q6d-b50", "tinybrain-joint-whole-v6-q6d-b50-serial-head", "tinybrain-joint-whole-v6-q6d-b50-dense-view", "tinybrain-joint-whole-v6-q6d-b50-dense-keep", "tinybrain-joint-whole-v6-q6d-b42-probe", "tinybrain-router-b18-serial700", "tinybrain-router-b18-serial0", "tinybrain-router-prep-view-down", "tinybrain-router-prep-view-down-cpu", "tinybrain-router-first-down", "tinybrain-router-first-down-cpu", "tinybrain-router-gate-shadow", "tinybrain-router-gate-cpu", "tinybrain-router-gate-rsp", "tinybrain-router-prep-pi6", "tinybrain-router-prep-cpu", "tinybrain-router-prep-selected", "tinybrain-router-choice-b18-cpu", "tinybrain-router-choice-b18-selected", "tinybrain-qw-handoff-700", "tinybrain-qw-handoff-zero", "tinybrain-router-choice-b10-auto", "tinybrain-router-b10-view", "tinybrain-router-b10-copy", "tinybrain-router-b10-conflict", "tinybrain-router-b10-clear", "tinybrain-router-b10-prior32", "tinybrain-router-b10-prior33", "tinybrain-router-prefill-control", "tinybrain-router-prefill-active", "tinybrain-joint-whole-v6-q6dfull4", "tinybrain-joint-whole-v6-q6dfull8", "tinybrain-joint-whole-v6-q6dqueue4-events", "tinybrain-joint-whole-v6-q6dqueue8-events", "tinybrain-joint-whole-v6-q6dfold27-four", "tinybrain-joint-whole-v6-q6dfold27-eight", "tinybrain-joint-whole-v6-prompt33-first1", "tinybrain-joint-whole-v6-prompt33-first32", "tinybrain-joint-whole-v6-prompt33-word1", "tinybrain-prompt33-ready16", "tinybrain-prompt33-ready32", "tinybrain-prompt33-totals16", "tinybrain-prompt33-totals32", "tinybrain-joint-whole-v6-prompt33-word16", "tinybrain-joint-whole-v6-prompt33-word32", "tinybrain-joint-whole-v6-q4wqueue4-events", "tinybrain-joint-whole-v6-q4wqueue8-events") and row.startswith(b"TBDS,END,"):
                    return verify_log(fixture, self.text, rom_zhash=rom_zhash)
                if fixture in ("tinybrain-joint-whole-v6-split", "tinybrain-joint-whole-v6-rebound", "tinybrain-joint-whole-v6-observed", "tinybrain-joint-whole-v6-lookahead", "tinybrain-joint-whole-v6-qi", "tinybrain-joint-whole-v6-sd", "tinybrain-joint-whole-v6-both", "tinybrain-joint-whole-v6-cost", "tinybrain-joint-whole-v6-controller-cost", "tinybrain-joint-whole-v6-controller-pair", "tinybrain-joint-whole-v6-bank2", "tinybrain-joint-whole-v6-bank3", "tinybrain-joint-whole-v6-q6sched", "tinybrain-joint-whole-v6-phase800", "tinybrain-joint-whole-v6-sdwait", "tinybrain-joint-whole-v6-q6equal", "tinybrain-joint-whole-v6-imem-dma", "tinybrain-joint-whole-v6-imem-pair", "tinybrain-joint-whole-v6-full-pair", "tinybrain-joint-whole-v6-token-control", "tinybrain-joint-whole-v6-token-rebind", "tinybrain-joint-whole-v6-token-matrixctl", "tinybrain-joint-whole-v6-token-matrix", "tinybrain-joint-whole-v6-token-voctl", "tinybrain-joint-whole-v6-token-vo", "tinybrain-joint-whole-v6-token-bankctl", "tinybrain-joint-whole-v6-token-bank", "tinybrain-joint-whole-v6-token-fourctl", "tinybrain-joint-whole-v6-token-four", "tinybrain-joint-whole-v6-token-vo-b10", "tinybrain-joint-whole-v6-token-vo-b10-off", "tinybrain-joint-whole-v6-token-vo-off", "tinybrain-joint-whole-v6-token-sdctl", "tinybrain-joint-whole-v6-token-sdplan", "tinybrain-joint-whole-v6-token-partial", "tinybrain-joint-whole-v6-token-costctl", "tinybrain-joint-whole-v6-token-costpartial", "tinybrain-joint-whole-v6-q4w", "tinybrain-joint-whole-v6-qi-pair", "tinybrain-joint-whole-v6-events", "tinybrain-joint-whole-v6-events-wide", "tinybrain-joint-whole-v6-q6d", "tinybrain-joint-whole-v6-q6d-control", "tinybrain-joint-whole-v6-q6d-events", "tinybrain-joint-whole-v6-q6d-control-events", "tinybrain-joint-whole-v6-queue4", "tinybrain-joint-whole-v6-queue8", "tinybrain-joint-whole-v6-queuepair4", "tinybrain-joint-whole-v6-queuepair8", "tinybrain-joint-whole-v6-q6dqueue4", "tinybrain-joint-whole-v6-q6dqueue8", "tinybrain-joint-whole-v6-b10-retain32", "tinybrain-joint-whole-v6-b10-retain48", "tinybrain-joint-whole-v6-b10-common32", "tinybrain-joint-whole-v6-b10-common48", "tinybrain-joint-whole-v6-q6dt4-base", "tinybrain-joint-whole-v6-q6dt4-attn", "tinybrain-joint-whole-v6-q6dt4-expert", "tinybrain-joint-whole-v6-q6dt4-both", "tinybrain-joint-whole-v6-q6dv-a", "tinybrain-joint-whole-v6-q6dv-b", "tinybrain-joint-whole-v6-q6dv-c", "tinybrain-joint-whole-v6-q6dvc-base", "tinybrain-joint-whole-v6-q6dvc-both", "tinybrain-joint-whole-v6-choosev-full", "tinybrain-joint-whole-v6-choosev-limited", "tinybrain-joint-whole-v6-choosev-arenaf", "tinybrain-joint-whole-v6-choosev-arenap", "tinybrain-joint-whole-v6-b18-common32", "tinybrain-joint-whole-v6-b18-common48", "tinybrain-joint-whole-v6-q6dt5x8", "tinybrain-joint-whole-v6-q6dt5x16", "tinybrain-joint-whole-v6-q6dshift0", "tinybrain-joint-whole-v6-q6dshift128", "tinybrain-router-choice-b10-cpu", "tinybrain-router-choice-b10-selected", "tinybrain-q6d-apcpu", "tinybrain-q6d-aprsp", "tinybrain-router-choice-fold-cpu", "tinybrain-router-choice-fold-selected", "tinybrain-router-prep-profile", "tinybrain-router-prep-make", "tinybrain-router-prep-dual", "tinybrain-router-prep-attn6", "tinybrain-router-prep-pack6", "tinybrain-sw-placement-conflict2", "tinybrain-sw-placement-clear2", "tinybrain-router-prep-copy", "tinybrain-router-prep-view", "tinybrain-router-prep-view-dual", "tinybrain-router-ordinary-view", "tinybrain-router-ordinary-copy", "tinybrain-router-b18-conflict", "tinybrain-router-b18-clear", "tinybrain-router-b18-hold460", "tinybrain-router-b18-loop340", "tinybrain-router-b18-loop440", "tinybrain-router-b18-empty540", "tinybrain-router-b18-early0", "tinybrain-router-b18-early800", "tinybrain-router-b18-rh048", "tinybrain-router-b18-rh108", "tinybrain-router-prep-cross-off", "tinybrain-router-prep-cross", "tinybrain-router-prep-op6", "tinybrain-router-q6h-ordinary", "tinybrain-router-q6h-resident", "tinybrain-router-b18-jv000", "tinybrain-joint-whole-v6-q6d-b42-head", "tinybrain-joint-whole-v6-q6d-b42-clock", "tinybrain-joint-whole-v6-q6d-b42", "tinybrain-joint-whole-v6-q6d-b50", "tinybrain-joint-whole-v6-q6d-b50-serial-head", "tinybrain-joint-whole-v6-q6d-b50-dense-view", "tinybrain-joint-whole-v6-q6d-b50-dense-keep", "tinybrain-joint-whole-v6-q6d-b42-probe", "tinybrain-router-b18-serial700", "tinybrain-router-b18-serial0", "tinybrain-router-prep-view-down", "tinybrain-router-prep-view-down-cpu", "tinybrain-router-first-down", "tinybrain-router-first-down-cpu", "tinybrain-router-gate-shadow", "tinybrain-router-gate-cpu", "tinybrain-router-gate-rsp", "tinybrain-router-prep-pi6", "tinybrain-router-prep-cpu", "tinybrain-router-prep-selected", "tinybrain-router-choice-b18-cpu", "tinybrain-router-choice-b18-selected", "tinybrain-qw-handoff-700", "tinybrain-qw-handoff-zero", "tinybrain-router-choice-b10-auto", "tinybrain-router-b10-view", "tinybrain-router-b10-copy", "tinybrain-router-b10-conflict", "tinybrain-router-b10-clear", "tinybrain-router-b10-prior32", "tinybrain-router-b10-prior33", "tinybrain-router-prefill-control", "tinybrain-router-prefill-active", "tinybrain-joint-whole-v6-q6dfull4", "tinybrain-joint-whole-v6-q6dfull8", "tinybrain-joint-whole-v6-q6dqueue4-events", "tinybrain-joint-whole-v6-q6dqueue8-events", "tinybrain-joint-whole-v6-q6dfold27-four", "tinybrain-joint-whole-v6-q6dfold27-eight", "tinybrain-joint-whole-v6-prompt33-first1", "tinybrain-joint-whole-v6-prompt33-first32", "tinybrain-joint-whole-v6-prompt33-word1", "tinybrain-prompt33-ready16", "tinybrain-prompt33-ready32", "tinybrain-prompt33-totals16", "tinybrain-prompt33-totals32", "tinybrain-joint-whole-v6-prompt33-word16", "tinybrain-joint-whole-v6-prompt33-word32", "tinybrain-joint-whole-v6-q4wqueue4-events", "tinybrain-joint-whole-v6-q4wqueue8-events") and row.startswith(b"TBDS,FAIL,"):
                    raise ValueError("unsuccessful split decision guest terminal")
                if fixture == "tinybrain-sd-probe" and row.startswith(b"TBZP,FAIL,"):
                    raise ValueError("unsuccessful SD probe terminal")
                if fixture == "tinybrain-sd-sizes" and row.startswith(b"TBZS,FAIL,"):
                    raise ValueError("unsuccessful SD sizes terminal")
                if fixture == "tinybrain-sd-edges" and row.startswith(b"TBZE,FAIL,"):
                    raise ValueError("unsuccessful SD edges terminal")
                if fixture == "tinybrain-sd-fresh" and row.startswith(b"TBZF,FAIL,"):
                    raise ValueError("unsuccessful SD fresh terminal")
                if fixture == "tinybrain-sd-lean" and row.startswith(b"TBZN,FAIL,"):
                    raise ValueError("unsuccessful SD lean terminal")
                if fixture == "tinybrain-sd-bands" and row.startswith(b"TBZB,FAIL,"):
                    raise ValueError("unsuccessful SD bands terminal")
                if fixture == "tinybrain-sd-gap" and row.startswith(b"TBZG,FAIL,"):
                    raise ValueError("unsuccessful SD gap terminal")
                if fixture == "tinybrain-sd-concurrent" and row.startswith(b"TBZC,FAIL,"):
                    raise ValueError("unsuccessful concurrent SD test")
                if fixture == "tinybrain-q4-issue" and row.startswith(b"TBQI,FAIL,"):
                    raise ValueError("unsuccessful Q4 issue terminal")
                if joint_tag and row.startswith((b"TBMS,END,", b"TBMS,FAIL,", b"TBMC,END,",
                                                 b"TBMC,FAIL,", b"TBML,END,", b"TBML,FAIL,")):
                    raise ValueError("wrong or unsuccessful joint guest terminal")
                if fixture == "tinybrain-fast-close" and row.startswith(b"TBFC,END,"):
                    return logs.verify(fixture, self.text)
                if fixture in logs.ANSWER_ENDS and row.startswith(logs.ANSWER_ENDS[fixture].encode()):
                    return sd_answer(self.text, fixture)
                if fixture == "tinybrain-affine-usb" and row.startswith(b"TBAQ,END,"):
                    # This fixture reports SP idle after its case summary.
                    continue
                if row.startswith((b"Q8,END,", b"Q8_SELECT,END,", b"Q8PI,END,",
                                   b"T64INV,END,", b"T64INV,FAIL,", b"TBA,END,", b"TBA,FAIL,",
                                   b"TBAF,END,", b"TBAF,FAIL,", b"TBAQ,END,", b"TBAQ,FAIL,",
                                   b"TBAO,END,", b"TBAO,FAIL,", b"TBAZ,END,", b"TBAZ,FAIL,",
                                   b"TBTR,END,", b"TBTR,FAIL,", b"TBTP,END,", b"TBTP,FAIL,", b"TBPT,END,", b"TBPT,FAIL,", b"TBPO,END,", b"TBPO,FAIL,", b"TBPD,END,", b"TBPD,FAIL,", b"TBCI,END,", b"TBCI,FAIL,", b"TBCT,END,", b"TBCT,FAIL,", b"TBR4,END,", b"TBR4,FAIL,", b"TBWS,END,", b"TBWS,FAIL,", b"TBGE,END,", b"TBGE,FAIL,", b"TBAP,END,", b"TBAP,FAIL,", b"TBEX,END,", b"TBEX,FAIL,", b"TBES,END,", b"TBES,FAIL,", b"TBSI,END,", b"TBSI,FAIL,", b"TBXI,END,", b"TBXI,FAIL,", b"TBSG,END,", b"TBSG,FAIL,", b"TBSH,END,", b"TBSH,FAIL,", b"TBSV,END,", b"TBSV,FAIL,", b"TBSW,END,", b"TBSW,FAIL,", b"TBSD,END,", b"TBSD,FAIL,", b"TBSE,END,", b"TBSE,FAIL,", b"TBST,END,", b"TBST,FAIL,", b"TBSC,END,", b"TBSC,FAIL,", b"TBFO,END,", b"TBFO,FAIL,", b"TBRA,END,", b"TBRA,FAIL,", b"TBGP,END,", b"TBGP,FAIL,", b"TBGO,END,", b"TBGO,FAIL,", b"TBGI,END,", b"TBGI,FAIL,", b"TBMX,END,", b"TBMX,FAIL,", b"TBAT,END,", b"TBAT,FAIL,", b"TBCC,END,", b"TBCC,FAIL,", b"TBCL,END,", b"TBCL,FAIL,", b"V6GP,END,", b"V6GP,FAIL,", b"V6OP,END,", b"V6OP,FAIL,", b"V6PT,END,", b"V6PT,FAIL,", b"V6PK,END,", b"V6PK,FAIL,",
                                   b"TBNV,END,", b"TBNV,FAIL,", b"TBND,END,", b"TBND,FAIL,", b"TBMG,END,", b"TBMG,FAIL,", b"TBMD,END,", b"TBMD,FAIL,", b"TBMT,END,", b"TBMT,FAIL,", b"TBMH,END,", b"TBMH,FAIL,", b"TBMA,END,", b"TBMA,FAIL,", b"TBJR,END,", b"TBJR,FAIL,", b"TBM3,END,", b"TBM3,FAIL,",
                                   b"T64STG,END,", b"T64STG,FAIL,",
                                   b"T64STF,END,", b"T64STF,FAIL,",
                                   b"SDOV,END,", b"JOINT,END,", b"CROSS,END,", b"ISSUE,END,",
                                   b"SUBMIT,END,", b"ATTN,END,", b"V6C,END,", b"V6P,END,",
                                   b"V6KA,END,", b"V6KA,FAIL,",
                                   b"V6KT,END,", b"V6KT,FAIL,",
                                   b"V6PA,END,", b"V6PA,FAIL,",
                                   b"V6S,END,", b"V6H,END,", b"V6B,END,", b"V6Q,END,",
                                   b"V6M,END,", b"V6X,END,", b"V6D,END,", b"V6V,END,",
                                   b"V6HP,END,", b"V6HP,FAIL,",
                                   b"V6HS,END,", b"V6HS,FAIL,",
                                   b"V6HD,END,", b"V6HD,FAIL,",
                                   b"V6U,END,", b"V6U,FAIL,", b"V6Z,END,", b"V6Z,FAIL,",
                                   b"V6Y,END,", b"V6Y,FAIL,",
                                   b"V6VB,END,", b"V6VB,FAIL,",
                                   b"V6X32,END,", b"V6X32,FAIL,",
                                   b"V6VT,END,", b"V6VT,FAIL,",
                                   b"V6XP,END,", b"V6XP,FAIL,",
                                   b"V6VP,END,", b"V6VP,FAIL,",
                                   b"V6R,END,", b"V6R,FAIL,", b"V6A,END,", b"V6A,FAIL,",
                                   b"V6AD,END,", b"V6AD,FAIL,",
                                   b"V6CP,END,", b"V6CP,FAIL,",
                                   b"V6G48,END,", b"V6G48,FAIL,",
                                   b"V6KV,END,", b"V6KV,FAIL,",
                                   b"V6KC,END,", b"V6KC,FAIL,",
                                   b"V6QT,END,", b"V6QT,FAIL,",
                                   b"V6QTS,END,", b"V6QTS,FAIL,",
                                   b"V6QO,END,", b"V6QO,FAIL,",
                                   b"V6QL,END,", b"V6QL,FAIL,",
                                   b"V6QW,END,", b"V6QW,FAIL,",
                                   b"V6QR,END,", b"V6QR,FAIL,",
                                   b"V6QX,END,", b"V6QX,FAIL,",
                                   b"V6QD,END,", b"V6QD,FAIL,",
                                   b"V6QC,END,", b"V6QC,FAIL,",
                                   b"V6LO,END,", b"V6LO,FAIL,", b"V6RT,END,", b"V6RT,FAIL,",
                                   b"HAC,END,", b"HAC,FAIL,", b"V6E,END,", b"V6E,FAIL,",
                                   b"V6L,END,", b"V6L,FAIL,", b"V6J,END,", b"V6J,FAIL,",
                                   b"V6HL,END,", b"V6HL,FAIL,",
                                   b"HAF,END,", b"HAF,FAIL,", b"HAP,END,", b"HAP,FAIL,",
                                   b"HPR,END,", b"HPR,FAIL,", b"HPN,END,", b"HPN,FAIL,",
                                   b"HQR,END,", b"HQR,FAIL,",
                                   b"HRP,END,", b"HRP,FAIL,",
                                   b"HRA,END,", b"HRA,FAIL,",
                                   b"HGS,END,", b"HGS,FAIL,",
                                   b"HCG,END,", b"HCG,FAIL,",
                                   b"HPI,END,", b"HPI,FAIL,",
                                   b"HVW,END,", b"HVW,FAIL,",
                                   b"HVP,END,", b"HVP,FAIL,",
                                   b"HVS,END,", b"HVS,FAIL,",
                                   b"H6W,END,", b"H6W,FAIL,",
                                   b"SAVE_DMA_COMPLETE,")):
                    raise ValueError("wrong or unsuccessful guest terminal")
            # Pay for received range rows only. A silent guest never gets
            # the worst-case transmission budget, even after a long stream.
            limit = deadline
            if fixture in ("sd-range", "sd-table"):
                limit = min(deadline + len(self.text)/WIRE_BYTES_PER_SECOND, time.monotonic()+300)
            if self.trace and aux_sent:
                # Read only. One entry is the host time before and after in ns, then the page.
                start = time.monotonic_ns()
                page = self.read_range(*TRACE_PAGE)
                self.trace.write(struct.pack(">QQ", start, time.monotonic_ns()) + page)
                if time.monotonic() >= limit:
                    raise TimeoutError("USB deadline")
                continue
            if self.frame(limit):
                raise ValueError("unexpected response during capture")


def sd_answer(raw, fixture="tinybrain-answer"):
    """Host and absent-cart traces are eligible for offline replay only."""
    result = logs.verify(fixture, raw)
    if result["mode"] != "sd":
        raise ValueError("expected a completed answer guest on SD")
    return result


def capture_terminal(target, result):
    if target == "generic-plain" or target in DECISION_FIXTURES:
        return result["terminal"]
    if target in logs.ANSWER_ENDS or target in ("tinybrain-fast-close", "pi-crossing", "tinybrain-inventory",
                                               "tinybrain-paths", *logs.STAGED_SERIES_TAGS):
        return result["terminal"]
    return logs.terminals(target)[-1 if result.get("mode") == "fallback" else 0]


def overlap_admission(wire):
    """Read the live mapping before lending the two cart pages to the guest."""
    values = {key: int.from_bytes(wire.exchange(b"c", key), "big") for key in (0, 3, 4)}
    if values[0] or values[3] & 1 or values[4]:
        raise ValueError("overlap requires ROM mapping, DD registers and IS-Viewer disabled")
    return values


def overlap_operator():
    if (os.environ.get("T64_SC64_HOLD_PATH") != "/Users/tech/T64-build/scan32-v4/state/cdb3-hold.json"
            or not os.environ.get("T64_SC64_RESERVATION_NAME")):
        raise ValueError("overlap requires the Mac operator hold path and named reservation")


def serial_timeout(start):
    # The returning overlap guest can drain PI and SC in two sequential
    # 6500 ms waits before acknowledging AUX. A timeout still means unknown.
    return 20 if start in DECISION_FIXTURES or start in ("tinybrain-joint-mixed-issue-control", "tinybrain-joint-mixed-issue-selected", "tinybrain-joint-session", "tinybrain-answer-overlap", "tinybrain-answer-serial", "tinybrain-sd-trace", "tinybrain-token-trace") else 10


def load_fill(plan, image_size):
    """Validate the full plan before opening the link or touching SDRAM."""
    if not isinstance(plan, dict):
        raise ValueError("invalid fill plan")
    if set(plan) == {"pieces", "header"}:
        pieces, entries = plan["pieces"], [plan["header"]]
        if not isinstance(pieces, list) or not pieces:
            raise ValueError("invalid fill pieces")
    elif set(plan) == {"writes"}:
        pieces, entries = [], plan["writes"]
        if not isinstance(entries, list) or not entries:
            raise ValueError("invalid SDRAM write list")
    else:
        raise ValueError("expected pieces and header, or USB-only writes")
    spans = []
    writes = []
    for entry in entries:
        if (not isinstance(entry, list) or len(entry) != 2
                or type(entry[0]) is not int or not isinstance(entry[1], str)):
            raise ValueError("invalid SDRAM write")
        address, encoded = entry
        data = bytes.fromhex(encoded)
        offset = address - PI_ROM_BASE
        if not data or offset % 2 or not image_size <= offset <= FILL_LIMIT - len(data):
            raise ValueError("fill header outside free ROM SDRAM")
        spans.append((offset, offset + len(data)))
        writes.append((offset, data))
    for piece in pieces:
        if (not isinstance(piece, list) or len(piece) != 3
                or any(type(value) is not int for value in piece)):
            raise ValueError("invalid fill piece")
        sector, count, address = piece
        start = address - PI_ROM_BASE
        end = start + count * SD_SECTOR_BYTES
        if (not 0 <= sector < sector + count <= 2**32 or start % 2
                or not image_size <= start < end <= FILL_LIMIT):
            raise ValueError(f"invalid fill piece at PI address {address:#x}")
        spans.append((start, end))
    spans.sort()
    if any(end > following for (_, end), (following, _) in zip(spans, spans[1:])):
        raise ValueError("overlapping fill destinations")
    return pieces, writes


def fill_sdram(wire, plan, stats):
    pieces, writes = plan
    started = time.monotonic()
    acquired = False
    step = "SD init"
    try:
        if pieces:
            wire.exchange(b"i", 0, 1)
            acquired = True
            for sector, count, address in pieces:
                offset = address - PI_ROM_BASE
                for delta in range(0, count, SD_READ_CHUNK):
                    size = min(SD_READ_CHUNK, count - delta)
                    step = f"SD read LBA {sector + delta} ({size} sectors)"
                    wire.exchange(b"s", offset + delta * SD_SECTOR_BYTES, size, sector=sector + delta)
                    stats["sectors"] += size
                stats["pieces"] += 1
            step = "SD deinit"
            acquired = False  # Don't reissue deinit if its reply fails.
            wire.exchange(b"i", 0, 0)
        step = "SDRAM header" if pieces else "USB SDRAM write"
        for offset, data in writes:
            wire.exchange(b"M", offset, len(data), header=data)
            if not pieces and wire.read_range(offset, len(data)) != data:
                raise ValueError(f"USB SDRAM write readback mismatch at {offset:#x}")
        if not pieces:
            stats["writes_verified"] = len(writes)
    except Exception as exc:
        stats["errors"].append(f"{step}: {exc}")
        if acquired:
            try:
                wire.exchange(b"i", 0, 0)
            except Exception as cleanup:
                stats["errors"].append(f"SD deinit: {cleanup}")
        raise
    finally:
        stats["seconds"] = time.monotonic() - started


def reuse_mark_window(layout):
    address, length = layout.get("mark_address"), layout.get("mark_bytes")
    if type(address) is not int or type(length) is not int:
        raise ValueError("missing reuse mark address or length")
    offset = address - PI_ROM_BASE
    if not ROM_LIMIT <= offset < offset + length <= FILL_LIMIT or offset % 2 or length % 2:
        raise ValueError("reuse marks outside the reserved SDRAM window")
    return offset, length


def load_reuse_mailbox(layout, encoded, registered_image, marks):
    legacy = layout.get("runtime_rom_bytes"), layout.get("runtime_rom_zhash")
    if marks is None or (registered_image != legacy
                         and list(registered_image) not in layout.get("runtime_roms", [])):
        raise ValueError("reuse requires the registered runtime ROM from the layout")
    address = layout.get("mailbox_address")
    length = layout.get("mailbox_bytes")
    if type(address) is not int or length != 160:
        raise ValueError("invalid Runtime2 mailbox layout")
    offset = address - PI_ROM_BASE
    mark_start, mark_length = marks
    if (offset % 2 or not registered_image[0] <= offset <= FILL_LIMIT - length
            or offset < mark_start + mark_length and mark_start < offset + length):
        raise ValueError("Runtime2 mailbox overlaps the ROM, reuse marks or save window")
    data = bytes.fromhex(encoded)
    if len(data) != length:
        raise ValueError("wrong Runtime2 mailbox length")
    magic, request, count, checksum, *tokens = struct.unpack(">40I", data)
    if (magic != 0x54363450 or not 0 <= request <= 24 or not 1 <= count <= 36
            or any(token >= 32000 for token in tokens[:count]) or any(tokens[count:])
            or checksum != request + count + sum(tokens[:count])):
        raise ValueError("invalid Runtime2 mailbox packet")
    return offset, data


def validate_mark_disjoint(fill, marks):
    if fill is None or marks is None:
        return
    pieces, writes = fill
    start, length = marks
    spans = [(offset, len(data)) for offset, data in writes]
    spans.extend((address - PI_ROM_BASE, count * SD_SECTOR_BYTES)
                 for _, count, address in pieces)
    if any(base < start + length and start < base + size for base, size in spans):
        raise ValueError("fill overlaps the reuse marks")


def invalidate_reuse_marks(wire, marks):
    offset, length = marks
    zeros = bytes(length)
    wire.exchange(b"M", offset, length, header=zeros)
    if wire.read_range(offset, length) != zeros:
        raise ValueError("reuse mark invalidation readback mismatch")
    return dict(offset=offset, bytes=length, zero_verified=True)


def transition(wire, start, target, image, receipt, checkpoint, timeout, *, fill=None,
               marks=None, mailbox=None):
    """Exactly one warm transition from a verified resident image."""
    checkpoint("identify")
    if wire.exchange(b"v") != b"SCv2":
        raise ValueError("unexpected cart identifier")
    receipt["firmware"] = struct.unpack(">HHI", wire.exchange(b"V"))
    if tuple(receipt.get("expected_firmware", receipt["firmware"])) != receipt["firmware"]:
        raise ValueError("firmware changed since the previous operation")
    checkpoint("check_resident")
    length, wanted = IMAGES[start]
    resident = wire.read_range(0, length)
    if digest(resident) != wanted:
        raise ValueError("resident ROM differs from the expected starting image")
    resume = "staged_receipt" in receipt or "silent_boot_receipt" in receipt
    if resume and (target != start or resident != image):
        raise ValueError("previously staged ROM readback mismatch")
    if mailbox is not None and (resume or fill is not None or resident != image
                                or "expected_firmware" not in receipt):
        raise ValueError("reuse requires the same resident ROM and preceding firmware, without fill")
    if target in DECISION_FIXTURES or target in ("tinybrain-sd-probe", "tinybrain-sd-sizes", "tinybrain-sd-edges", "tinybrain-sd-fresh", "tinybrain-sd-lean", "tinybrain-sd-bands", "tinybrain-sd-gap", "tinybrain-sd-concurrent", "tinybrain-rolling-range", "tinybrain-rolling-scale") or target in ("tinybrain-joint-decision-single", "tinybrain-joint-decision-two", "tinybrain-joint-mixed-issue-control", "tinybrain-joint-mixed-issue-selected", "tinybrain-joint-session", "tinybrain-answer-overlap", "tinybrain-answer-serial", "tinybrain-sd-trace", "tinybrain-token-trace", "tinybrain-pi-tight", "tinybrain-pi-packed", "tinybrain-packed-overlap", "tinybrain-staged-gate", "tinybrain-staged-share", "tinybrain-staged-use", "tinybrain-staged-pair", "tinybrain-staged-native", "tinybrain-staged-direct", "tinybrain-staged-mixed", "tinybrain-staged-mixed-direct", "tinybrain-staged-mixed-trace", "tinybrain-staged-mixed-head", "tinybrain-staged-mixed-all", "tinybrain-staged-three", "tinybrain-staged-route", "tinybrain-staged-resident", "tinybrain-staged-resident-attention", "tinybrain-staged-resident-expert", "tinybrain-staged-resident-frequency", "tinybrain-staged-resident-sigmoid", "tinybrain-planned-resident", "tinybrain-live-resident", "tinybrain-live-cold", "tinybrain-live-slots", "tinybrain-fixed-slots", "tinybrain-ahead-active", "tinybrain-ahead-serial", "tinybrain-down-active", "tinybrain-down-serial", "tinybrain-head-pi-active", "tinybrain-head-pi-serial", "tinybrain-joint-guest", "tinybrain-joint-placement", "tinybrain-joint-homes", "tinybrain-joint-carry", "tinybrain-down-pages-control", "tinybrain-down-pages-early", "tinybrain-down-cache-range", "tinybrain-down-cache-index", "tinybrain-down-cache-whole", "tinybrain-down-cache-scale", "tinybrain-strip-cache-whole", "tinybrain-strip-cache-scale", "tinybrain-strip-stock", "tinybrain-strip-strip", "tinybrain-joint-ring-serial", "tinybrain-joint-ring-rolling", "tinybrain-expert-pi-serial", "tinybrain-expert-pi-active", "tinybrain-cache-range", "tinybrain-cache-index", "tinybrain-joint-trace", "tinybrain-pages-control", "tinybrain-pages-overlap", "tinybrain-joint-pages-control", "tinybrain-joint-pages-early", "tinybrain-joint-attention-active", "tinybrain-joint-attention-serial", "tinybrain-joint-address-clock-control", "tinybrain-joint-address-clock-selected", "tinybrain-joint-b10-fixed", "tinybrain-joint-b10-moved", "tinybrain-joint-b10-early", "tinybrain-joint-exchange", "tinybrain-joint-fill", "tinybrain-compiled-resident", "tinybrain-staged-resident-b10", "tinybrain-staged-resident-b10-frequency"):
        checkpoint("overlap_config")
        receipt["overlap_config"] = overlap_admission(wire)
    receipt["sram_before"] = wire.state()
    if receipt.get("expected_sram", receipt["sram_before"]) != receipt["sram_before"]:
        raise ValueError("SRAM changed since the previous operation")
    checkpoint("ping")
    wire.exchange(b"X", PING)
    receipt["state"] = "unresolved"
    if not resume or marks is not None:
        checkpoint("halt")
        wire.exchange(b"X", HALT)
        if mailbox is not None:
            checkpoint("write_mailbox")
            offset, payload = mailbox
            previous_marks = wire.read_range(*marks)
            wire.exchange(b"M", offset, len(payload), header=payload)
            if wire.read_range(offset, len(payload)) != payload:
                raise ValueError("Runtime2 mailbox readback mismatch")
            if wire.read_range(*marks) != previous_marks:
                raise ValueError("reuse marks changed during mailbox write")
            receipt["reuse_marks"] = dict(offset=marks[0], bytes=marks[1], preserved=True)
            receipt["reuse_mailbox"] = dict(offset=offset, bytes=len(payload), readback_verified=True)
        elif marks is not None:
            checkpoint("invalidate_reuse")
            receipt["reuse_marks"] = invalidate_reuse_marks(wire, marks)
    if not resume and mailbox is None:
        checkpoint("stage")
        wire.exchange(b"M", 0, len(image), image=image)
        checkpoint("readback")
        if wire.read_range(0, len(image)) != image:
            raise ValueError("staged ROM readback mismatch")
    receipt["readback_verified"] = True
    if fill is not None:
        checkpoint("fill")
        fill_sdram(wire, fill, receipt["fill"])
    checkpoint("warm_boot")
    wire.listening = True
    if hasattr(wire.link, "trace_capture_reads"):
        wire.link.trace_capture_reads()
    wire.exchange(b"X", REBOOT)
    checkpoint("capture")
    if target in DECISION_FIXTURES:
        wire.result(target, time.monotonic() + timeout, rom_zhash=digest(image))
    else:
        wire.result(target, time.monotonic() + timeout)
    checkpoint("verify_state")
    receipt["sram_after"] = wire.state()
    if receipt["sram_after"] != receipt["sram_before"]:
        raise ValueError("SRAM changed during run")
    # The state reads may also deliver debug packets queued after END.
    receipt["result"] = sd_answer(wire.text, target) if target in logs.ANSWER_ENDS else verify_log(target, wire.text, rom_zhash=digest(image) if target in DECISION_FIXTURES else None)
    receipt["terminal"] = capture_terminal(target, receipt["result"])
    receipt["state"] = target


SCATTER_FAILED_LOG = "ea6d070321b7155e7021d6f676c081ceafcd6361c6215e60bbfe1eca89779192"
RANGE_FAILED_LOG = "65cbce234c536c5ba88788301270a770fb9ecbeec4cf19ee208bff33fc9b2729"
V6P_ACCOUNTING_LOG = "e0828fc8f1de1babf4376958b8be71432b4815b188ef98405c00943fa0c0e9f6"
V6H_FAILED_LOG = "0fadfbca78477b610936d56faa9dbdbe0d8cc5d54558d07faad8275c2ab98214"
TBFC_FAILED_LOG = "3f37c0c572a4d4978e78a20f19cbc6fa7ef55e93ed44eb8c56ebfa2d6b4fc9c5"
TBFC_FAILED_END = [
    b"TBFC,PI,at=reopen,tuple=0x020f0c05,status=0x0000000c,armed=0",
    b"TBFC,OFF,sampled=0,raw=0x00000000,pi_after=0x0000000c,restored=0,error=0,denied=0",
    b"TBFC,END,mode=sd,reason=checked,generated=0,positions=23,calls=2,sectors=3,"
    b"release=0,reopen=0,restored=0,ok=0",
]
TBAF_FAILED_LOG = "8980b6dce1994f7fd60ba2e8373305ffcd3072f70a817a87f6954246cc7eb1cc"
TBAF_FAILED_END = [
    b"TBAF,FAST,available=1,restored=0,error=0,denied=0",
    b"TBAF,END,mode=sd,reason=stop,generated=4,positions=27,infer=24656809477,"
    b"total=24666750772,release=0,reopen=0,restored=0,ok=0",
]
V6Z_FAILED_LOG = "382ef0bbb722ab8e0198daf071816090f965fd3c963a71a80bfa240269b2df27"


def reviewed_v6p(previous, raw, serial, mode):
    """Identify the resident only. Do not amend the rejected timing receipt."""
    start = "v6-consumer-pi"
    if (previous.get("action") != "capture" or previous.get("target") != start
            or previous.get("start") != "idle" or previous.get("status") != "failed"
            or previous.get("state") != "unresolved" or previous.get("phase") != "capture"
            or previous.get("evidence") != mode+"-attempt" or previous.get("serial") != serial
            or previous.get("readback_verified") is not True or not previous.get("sram_before")
            or previous.get("sram_after") or not previous.get("firmware")
            or (previous.get("rom_bytes"),previous.get("rom_zhash")) != IMAGES[start]
            or previous.get("error") != "ValueError: wrong consumer accounting or identity"
            or digest(raw) != V6P_ACCOUNTING_LOG):
        raise ValueError("expected reviewed V6P accounting failure")
    lines = logs.unpad(raw).decode("utf-8",errors="replace").splitlines()
    diagnostic = logs.v6_consumer_pi_log.verify([r for r in lines if r.startswith("V6P,")],
                                               diagnostic=True)
    residual = [c["unassigned"] for c in diagnostic["cases"]]
    if (diagnostic["mode"] != "image_c" or diagnostic["timing_usable"]
            or residual != [0,0,0,1,0,1,1,1,0,1,1,1,1,0,0,1]):
        raise ValueError("unexpected V6P residuals or profile")
    return dict(rejected_residuals=residual, failed_log_zhash=V6P_ACCOUNTING_LOG,
                expected_sram=previous["sram_before"], expected_firmware=previous["firmware"])


def run(args, *, session, serial, revision, physical=False,
        expected_firmware=None, expected_sram=None):
    target = args.fixture
    start = "idle"
    mode = "physical" if physical else "synthetic"
    receipt = dict(status="incomplete", action=args.action, evidence=mode + "-attempt",
                   started_utc=utc(), state="unverified", serial=args.serial, target=target,
                   reservation=os.environ.get("T64_SC64_RESERVATION_NAME"),
                   revision=revision, automatic_restore=False, config_expected=CONFIG)
    silent_idle = getattr(args, "after_silent_checkpoint", None)
    failed_verify = getattr(args, "after_verify_timeout", None)
    rejected_layout = getattr(args, "after_handoff_layout", None)
    rejected_guest = getattr(args, "after_rejected_guest", None)
    rejected_consumer = getattr(args, "after_consumer_accounting", None)
    if rejected_consumer:
        if target != "idle" or args.action != "restore":
            raise ValueError("the reviewed V6P receipt is for idle restoration only")
        start = "v6-consumer-pi"
        receipt.update(rejected_consumer=str(rejected_consumer), **reviewed_v6p(
            json.loads(rejected_consumer.read_text()),
            rejected_consumer.with_name("usb.log").read_bytes(),args.serial,mode))
    elif rejected_guest and json.loads(rejected_guest.read_text()).get("target") == "tinybrain-joint-whole-v6-q6dqueue4-events":
        # The unmodified event stream has ambiguous attention job IDs. Replay
        # the independently decodable session before restoring this one image.
        previous = json.loads(rejected_guest.read_text())
        raw = rejected_guest.with_name("usb.log").read_bytes()
        start = previous["target"]
        if (target != "idle" or args.action != "restore" or not physical
                or digest(rejected_guest.read_bytes()) != "f791f1f8f819c06b72e4d4bf7b3030c230396033c5065787585413ce511abaee"
                or digest(raw) != "754359805593ba05e688c4b3cc6c5da408085b47c5923463774d4e24764c4b2d"
                or previous.get("status") != "failed" or previous.get("phase") != "capture"
                or previous.get("state") != "unresolved" or previous.get("start") != "idle"
                or previous.get("action") != "capture" or previous.get("serial") != args.serial
                or previous.get("error") != "ValueError: duplicate transfer edge"
                or previous.get("readback_verified") is not True
                or (previous.get("rom_bytes"), previous.get("rom_zhash")) != IMAGES[start]
                or not previous.get("firmware") or not previous.get("sram_before")
                or previous.get("sram_after")):
            raise ValueError("expected the reviewed Q6D event failure")
        lines = [s.strip() for s in raw.decode().splitlines()
                 if s.startswith("TB") and s[4:5] == ","
                 and not s.startswith(("TBDS,EV,", "TBDS,EVMETA,"))]
        witness = logs._validator("tinybrain_plan_observation_log",
                                  "tinybrain_staged_native/plan_observation.py", entry="_queue_witness")
        decode = logs._validator("tinybrain_plan_observation_log",
                                 "tinybrain_staged_native/plan_observation.py", entry="decode_dense_backing")
        lines, queue = witness(lines, 4)
        decoded = decode(lines, physical=True, rom_zhash=previous["rom_zhash"],
                         placement_pin="c0e77e3d36233e67f9c50ea04805ab34f3b381e4efcd5ce53ca6e3267d6523e8",
                         offset=0x480, early_pi=(26,)*12, suffix_early=(11,)*12,
                         expert_prefix=dict.fromkeys(range(12), (16, 15)), q6_down=True)
        if decoded.get("terminal") != "TBDS,END,prompt=23,steps=3,stop=1,bad=0,drain=1,release=1":
            raise ValueError("Q6D base session did not complete")
        receipt.update(failed_guest_receipt=str(rejected_guest), failed_log_zhash=digest(raw),
                       replayed_terminal=decoded["terminal"], replayed_queue=queue,
                       expected_sram=previous["sram_before"], expected_firmware=previous["firmware"])
    elif rejected_guest and json.loads(rejected_guest.read_text()).get("target") == "tinybrain-sd-trace":
        previous = json.loads(rejected_guest.read_text())
        raw = rejected_guest.with_name("usb.log").read_bytes()
        start = "tinybrain-sd-trace"
        decoded = logs.verify(start, raw)
        if (target != "idle" or args.action != "restore" or not physical
                or digest(rejected_guest.read_bytes()) != "dd25bfeeac978db1fd51cf89bd5983b6df912cf1145cef787da7368c99916625"
                or digest(raw) != "ed81afa5b81a058f378b2993a40315b15eecd8166318eea9e8344e4a1fbe9254"
                or previous.get("revision") != {"runner": "d8300df2e787fd8aac51698e3f5fc621ebd3b6b5", "transport": "e5f67c0bf0ce699098f11b851d582b138b4ff0db"}
                or previous.get("status") != "failed" or previous.get("phase") != "release"
                or previous.get("state") != "unresolved" or previous.get("start") != "idle"
                or previous.get("action") != "capture" or previous.get("serial") != args.serial
                or previous.get("error") != "KeyError: 'completed_sd_answer'"
                or previous.get("readback_verified") is not True
                or (previous.get("rom_bytes"), previous.get("rom_zhash")) != IMAGES[start]
                or not previous.get("firmware") or not previous.get("sram_before")
                or previous.get("sram_after") != previous.get("sram_before")
                or decoded != previous.get("result") or decoded.get("mode") != "sd"
                or decoded.get("terminal") != previous.get("terminal")):
            raise ValueError("expected the reviewed TBTR release failure")
        receipt.update(failed_guest_receipt=str(rejected_guest), failed_log_zhash=digest(raw),
                       expected_sram=previous["sram_before"], expected_firmware=previous["firmware"])
    elif rejected_guest:
        # s1 cleared its recorder. r43_1 stopped at HEAD 34 of 41 with event
        # overflow, disarmed and completed its landing checks. Neither log
        # supplies a measurement. Use only to identify the resident for idle.
        previous = json.loads(rejected_guest.read_text())
        start = previous.get("target")
        failure = "ValueError: wrong or unsuccessful guest terminal"
        if start in ("tinybrain-inventory", "tinybrain-paths"):
            # The unsuccessful scan is never accepted as a directory listing.
            # Bind its complete, released terminal and exact USB to the failed
            # capture. Only a separate explicit idle transition can follow.
            wanted = previous.get("failed_log_zhash")
            if not wanted or previous.get("revision") != revision:
                raise ValueError("expected the pinned rejected inventory runner")
        elif start == "tinybrain-joint-pages-control":
            # This exact rejected timing capture may identify the resident for idle only.
            wanted = "4509e46120246d08dd7538f6b8f3080e52b8b1c30ca7b9f5a781fea013adf18d"
            suffix = [b"TBJW,STATE,calls=14428,stages=11596,arms=14428,restores=14428,mode=0x5b060004,boot=0x03071240,quiesced=1,error=0",
                      b"TBJW,END,prompt=23,steps=3,stop=1,bad=0,drain=1,release=1"]
            failure = "ValueError: TBMT operator order or nesting"
            if physical and previous.get("revision") != {"runner": "e90181ffda0a06fee0c942399c1ddff44b45ba0b", "transport": "e5f67c0bf0ce699098f11b851d582b138b4ff0db"}:
                raise ValueError("unexpected failed TBJW revision")
        elif start == "tinybrain-fast-close":
            # The changed PI tuple prevented the endpoint read. Identify this
            # resident for idle restoration only. No endpoint value was observed.
            wanted = TBFC_FAILED_LOG
            suffix = TBFC_FAILED_END
            failure = "ValueError: TBFC failed observation or handback; preserve raw log"
            if physical and previous.get("revision") != {
                    "runner": "59dbc7b1e65bf54e2dcca7b3812f3af083f8e984",
                    "transport": "118469f059ac72b1767b676163c447733f42d769"}:
                raise ValueError("unexpected failed TBFC revision")
        elif start == "tinybrain-answer-fast":
            # The per-read fence checked drain, boot and disarm before return.
            # The separate observation after cart_init failed. Preserve failure
            # and use this one complete log only to return that resident to idle.
            wanted = TBAF_FAILED_LOG
            suffix = TBAF_FAILED_END
            failure = "ValueError: TBA invalid END or failed cleanup"
            if physical and previous.get("revision") != {
                    "runner": "5a214ffbd625c503253077522770070517bf87b3",
                    "transport": "118469f059ac72b1767b676163c447733f42d769"}:
                raise ValueError("unexpected failed TBAF revision")
        elif start == "v6-value-decode":
            # Each hand-scheduled case disagreed on 11 logits. The PI
            # guard and restore checks passed. Identify this resident only.
            wanted = V6Z_FAILED_LOG
            suffix = [b"V6Z,END,mode=image_c,cases=12,errors=4,restored=1"]
        elif start == "v6-head-stream":
            # The fast profile expired before leave. The guest checks PI
            # idle, boot timing and disarm before emitting its terminal.
            # This exact rejected log identifies the resident for idle only.
            wanted = V6H_FAILED_LOG
            suffix = [b"V6H,TRANSPORT,bytes=2142000,bad=2133425",
                      b"V6H,END,mode=image_c,cases=10,errors=4,restored=0"]
        elif start == "sd-range":
            wanted = RANGE_FAILED_LOG
            suffix = [b"SDOV,END,mode=image_c,cases=2,errors=1"]
        elif start == "pi-scatter":
            wanted = SCATTER_FAILED_LOG
            suffix = [b"PROJ,END,mode=image_c,cases=1,errors=1", b"Q8PIPE,END,pass=0,errors=1",
                      b"Q8,END,pass=0,errors=1"]
        elif start in logs.PLAIN_GUESTS:
            # Plain guests print FAIL, then keep answering AUX. This identifies the
            # resident for idle only; transition still checks image, SRAM and AUX.
            raw = rejected_guest.with_name("usb.log").read_bytes()
            wanted, suffix = digest(raw), [raw.splitlines()[-1]]
            if not suffix[0].startswith(logs.PLAIN_GUESTS[start][0].encode() + b",FAIL,"):
                raise ValueError("plain guest did not end with FAIL")
            failure = "ValueError: unsuccessful guest terminal: " + suffix[0].decode()
        else:
            raise ValueError("unreviewed rejected guest")
        if (target != "idle" or args.action != "restore" or previous.get("action") != "capture"
                or (previous.get("start") != "idle" and start not in logs.PLAIN_GUESTS) or previous.get("target") != start
                or previous.get("status") != "failed" or previous.get("state") != "unresolved"
                or previous.get("phase") != "capture" or previous.get("evidence") != mode+"-attempt"
                or previous.get("error") != failure
                or previous.get("readback_verified") is not True or previous.get("serial") != args.serial
                or (previous.get("rom_bytes"), previous.get("rom_zhash")) != IMAGES[start]
                or not previous.get("firmware") or not previous.get("sram_before")
                or previous.get("sram_after")):
            raise ValueError("expected the reviewed guest failure")
        raw = rejected_guest.with_name("usb.log").read_bytes()
        if digest(raw) != wanted:
            raise ValueError("unexpected guest failure log")
        if start in ("tinybrain-inventory", "tinybrain-paths"):
            rejected = logs.verify(start, raw, rejected_inventory=True)
            receipt["rejected_inventory_terminal"] = rejected["terminal"]
        elif raw.splitlines()[-len(suffix):] != suffix:
            raise ValueError("unexpected guest failure log")
        receipt.update(failed_guest_receipt=str(rejected_guest), failed_log_zhash=wanted,
                       expected_sram=previous["sram_before"], expected_firmware=previous["firmware"])
    elif rejected_layout:
        # The linked guest prints the eight page rows before CHAIN_LAYOUT.
        # A corrected replay supplies the terminal only. The failed receipt
        # stays untouched and all live checks in transition still apply.
        previous = json.loads(rejected_layout.read_text())
        start = "sd-handoff"
        if (target != "idle" or args.action != "restore" or previous.get("action") != "capture"
                or previous.get("start") != "idle" or previous.get("target") != start
                or previous.get("status") != "failed" or previous.get("state") != "unresolved"
                or previous.get("phase") != "capture" or previous.get("evidence") != mode+"-attempt"
                or previous.get("error") != "ValueError: expected SDOV CHAIN_LAYOUT"
                or previous.get("readback_verified") is not True or previous.get("serial") != args.serial
                or previous.get("rom_zhash") != IMAGES[start][1] or not previous.get("firmware")
                or not previous.get("sram_before") or previous.get("sram_after")):
            raise ValueError("expected the reviewed handoff layout failure")
        replay = logs.verify(start, rejected_layout.with_name("usb.log").read_bytes())
        if replay.get("mode") != "image_c" or not replay.get("timing_usable"):
            raise ValueError("incomplete handoff replay")
        receipt.update(handoff_layout_receipt=str(rejected_layout), replayed_terminal=logs.terminals(start)[0],
                       expected_sram=previous["sram_before"], expected_firmware=previous["firmware"])
    elif failed_verify:
        # A completed guest can outlive the host's stream digest deadline.
        # Replay before opening the port. The normal transition then checks
        # live firmware, resident image, config and original SRAM before AUX.
        previous = json.loads(failed_verify.read_text())
        start = previous.get("target")
        if (target != "idle" or args.action != "restore" or
                start not in IMAGES or start == "idle" or
                previous.get("start") != "idle" or previous.get("action") != "capture" or
                previous.get("status") != "failed" or previous.get("state") != "unresolved" or
                previous.get("phase") != "verify_state" or previous.get("sram_after") or
                previous.get("evidence") != mode + "-attempt" or
                previous.get("serial") != args.serial or previous.get("readback_verified") is not True or
                previous.get("rom_zhash") != IMAGES[start][1] or
                not previous.get("firmware") or not previous.get("sram_before") or
                not previous.get("error", "").startswith((
                    "TimeoutExpired: Command '['zhash', '-']' timed out after ",
                    "TimeoutExpired: Command '['zhash', '--no-catalog', '-']' timed out after "))):
            raise ValueError("expected a post-terminal SRAM digest timeout")
        raw = failed_verify.with_name("usb.log").read_bytes()
        replay = sd_answer(raw, start) if start in logs.ANSWER_ENDS else verify_log(start, raw, rom_zhash=previous.get("rom_zhash"))
        receipt.update(verify_timeout_receipt=str(failed_verify),
                       replayed_terminal=capture_terminal(start, replay),
                       expected_sram=previous["sram_before"], expected_firmware=previous["firmware"])
    elif args.resume_silent_mixed or silent_idle:
        # The mixed-phase and checkpoint boots had verified bytes and two
        # binary packets but no guest text. A new boot may use the same RAM only
        # after live image, firmware, config, SRAM and AUX echo all match.
        failed = silent_idle or args.resume_silent_mixed
        previous = json.loads(failed.read_text())
        if silent_idle:
            # A second boot reached only the screenshot header again. Return
            # to idle via the usual verified HALT/stage path, never replay it.
            if (target != "idle" or args.action != "restore" or not previous.get("silent_boot_receipt")
                    or previous.get("expected_sram") != previous.get("sram_before")
                    or previous.get("expected_firmware") != previous.get("firmware")):
                raise ValueError("expected reviewed in-place checkpoint failure")
            start = "checkpoint"
            receipt["failed_checkpoint_receipt"] = str(failed)
        else:
            if target not in ("mixed", "checkpoint") or args.action != "capture":
                raise ValueError("unsupported silent boot")
            start = target
            receipt["silent_boot_receipt"] = str(failed)
        if (previous.get("action") != "capture" or previous.get("start") != (start if silent_idle else "idle") or
                previous.get("target") != start or previous.get("phase") != "capture" or
                previous.get("status") != "failed" or previous.get("state") != "unresolved" or
                previous.get("evidence") != mode + "-attempt" or
                previous.get("serial") != args.serial or previous.get("terminal") or
                not previous.get("error", "").startswith("TimeoutError:") or
                previous.get("readback_verified") is not True or
                previous.get("other_debug_packets") != 2 or
                (start == "checkpoint" and previous.get("nontext_type_bytes") != {"5:4": 1, "3:16": 1}) or
                previous.get("rom_zhash") != IMAGES[start][1] or
                previous.get("rom_bytes") != IMAGES[start][0] or
                not previous.get("sram_before") or not previous.get("firmware") or
                failed.with_name("usb.log").stat().st_size):
            raise ValueError("expected reviewed silent mixed boot or checkpoint timeout")
        receipt.update(expected_sram=previous["sram_before"], expected_firmware=previous["firmware"])
    elif args.resume_staged:
        # A completed SDRAM upload was followed by a failed read, before
        # REBOOT. Check the actual resident bytes in a new locked session.
        # Never upload or HALT again on this path.
        failed = args.resume_staged
        previous = json.loads(failed.read_text())
        if (previous.get("status") != "failed" or previous.get("phase") != "readback" or
                not previous.get("error", "").startswith("TimeoutError:") or
                previous.get("readback_verified") or previous.get("target") != target or
                previous.get("action") != args.action or previous.get("serial") != args.serial or
                previous.get("evidence") != mode + "-attempt" or
                previous.get("rom_zhash") != IMAGES[target][1] or
                previous.get("rom_bytes") != IMAGES[target][0] or
                not previous.get("sram_before") or not previous.get("firmware") or
                failed.with_name("usb.log").stat().st_size):
            raise ValueError("expected a reviewed readback timeout before guest boot")
        start = target
        receipt.update(staged_receipt=str(failed), expected_sram=previous["sram_before"],
                       expected_firmware=previous["firmware"])
    elif args.after_rejected_split:
        # A human-reviewed terminal can establish *which image to look for*.
        # Do not promote the failed capture or reuse its timing. The locked
        # transition must still read back the image, firmware, config and SRAM
        # before issuing any AUX command, even PING.
        failed = args.after_rejected_split
        previous = json.loads(failed.read_text())
        start = "reduce"
        if (target not in ("select", "idle") or args.after or
                previous.get("status") != "failed" or previous.get("phase") != "capture" or
                previous.get("error") != "ValueError: stage sum differs from band_total" or
                previous.get("action") != "capture" or previous.get("start") != "idle" or
                previous.get("target") != start or previous.get("readback_verified") is not True or
                previous.get("evidence") != mode + "-attempt" or
                previous.get("serial") != args.serial or not previous.get("firmware") or
                previous.get("rom_zhash") != IMAGES[start][1] or not previous.get("sram_before")):
            raise ValueError("expected the reviewed reducer split failure")
        diagnostic = logs.verify(start, failed.with_name("usb.log").read_bytes(),
                                 diagnose_splits=True)
        if diagnostic["stage_timing"] != "rejected":
            raise ValueError("the log does not reproduce the split failure")
        receipt.update(rejected_split=str(failed), rejected_residuals=diagnostic["residuals"],
                       expected_sram=previous["sram_before"], expected_firmware=previous["firmware"])
    elif args.after:
        previous = json.loads(args.after.read_text())
        start = previous.get("target")
        accepted = logs.terminals(start) if start in IMAGES else ()
        if start in DECISION_FIXTURES:
            if start not in IMAGES or previous.get("rom_zhash") != IMAGES[start][1]:
                raise ValueError("decision receipt ROM digest mismatch")
            accepted = (verify_log(start, args.after.with_name("usb.log").read_bytes(),
                                   rom_zhash=previous["rom_zhash"])["terminal"],)
        if start == "tinybrain-fast-close":
            accepted = (logs.verify(start, args.after.with_name("usb.log").read_bytes())["terminal"],)
        if start in logs.ANSWER_ENDS:
            # The final Count and generated length vary with every execution.
            accepted = (sd_answer(args.after.with_name("usb.log").read_bytes(), start)["terminal"],)
        reuse_requested = getattr(args, "reuse_mailbox_data", None) is not None
        if (start not in IMAGES or start == "idle" or (start == target and not reuse_requested) or
                previous.get("status") != "complete" or previous.get("state") != start or
                previous.get("evidence") != mode + "-capture" or
                previous.get("serial") != args.serial or
                previous.get("rom_zhash") != IMAGES[start][1] or
                previous.get("terminal") not in accepted or
                not previous.get("sram_before") or
                previous["sram_before"] != previous.get("sram_after")):
            raise ValueError("previous receipt does not establish a successful matching run")
        receipt["expected_sram"] = previous["sram_after"]
        if reuse_requested:
            if (previous.get("action") != "capture" or previous.get("readback_verified") is not True
                    or not previous.get("firmware") or IMAGES[start] != IMAGES[target]
                    or previous.get("rom_bytes") != IMAGES[start][0]):
                raise ValueError("reuse requires the exact registered resident capture and firmware")
            receipt["expected_firmware"] = previous["firmware"]
    elif target == "idle":
        raise ValueError("restoration requires the preceding receipt")
    for key, value in (("expected_firmware", expected_firmware), ("expected_sram", expected_sram)):
        if value is None:
            continue
        if key in receipt and receipt[key] != value:
            raise ValueError(f"operator pin conflicts with preceding receipt: {key}")
        receipt[key] = value
    if physical and any(name in (start, target) for name in ("tinybrain-joint-decision-single", "tinybrain-joint-decision-two", "tinybrain-joint-mixed-issue-control", "tinybrain-joint-mixed-issue-selected", "tinybrain-joint-session", "tinybrain-answer-overlap", "tinybrain-answer-serial", "tinybrain-sd-trace", "tinybrain-token-trace", "tinybrain-pi-tight", "tinybrain-pi-packed", "tinybrain-packed-overlap", "tinybrain-staged-gate", "tinybrain-staged-share", "tinybrain-staged-use", "tinybrain-staged-pair", "tinybrain-staged-native", "tinybrain-staged-direct", "tinybrain-staged-mixed", "tinybrain-staged-mixed-direct", "tinybrain-staged-mixed-trace", "tinybrain-staged-mixed-head", "tinybrain-staged-mixed-all", "tinybrain-staged-three", "tinybrain-staged-route", "tinybrain-staged-resident", "tinybrain-staged-resident-attention", "tinybrain-staged-resident-expert", "tinybrain-staged-resident-frequency", "tinybrain-staged-resident-sigmoid", "tinybrain-planned-resident", "tinybrain-live-resident", "tinybrain-live-cold", "tinybrain-live-slots", "tinybrain-fixed-slots", "tinybrain-ahead-active", "tinybrain-ahead-serial", "tinybrain-down-active", "tinybrain-down-serial", "tinybrain-head-pi-active", "tinybrain-head-pi-serial", "tinybrain-joint-guest", "tinybrain-joint-placement", "tinybrain-joint-homes", "tinybrain-joint-carry", "tinybrain-down-pages-control", "tinybrain-down-pages-early", "tinybrain-down-cache-range", "tinybrain-down-cache-index", "tinybrain-down-cache-whole", "tinybrain-down-cache-scale", "tinybrain-strip-cache-whole", "tinybrain-strip-cache-scale", "tinybrain-strip-stock", "tinybrain-strip-strip", "tinybrain-joint-ring-serial", "tinybrain-joint-ring-rolling", "tinybrain-expert-pi-serial", "tinybrain-expert-pi-active", "tinybrain-cache-range", "tinybrain-cache-index", "tinybrain-joint-trace", "tinybrain-pages-control", "tinybrain-pages-overlap", "tinybrain-joint-pages-control", "tinybrain-joint-pages-early", "tinybrain-joint-attention-active", "tinybrain-joint-attention-serial", "tinybrain-joint-address-clock-control", "tinybrain-joint-address-clock-selected", "tinybrain-joint-b10-fixed", "tinybrain-joint-b10-moved", "tinybrain-joint-b10-early", "tinybrain-joint-exchange", "tinybrain-joint-fill", "tinybrain-compiled-resident", "tinybrain-staged-resident-b10", "tinybrain-staged-resident-b10-frequency")):
        overlap_operator()
    if physical and (start in DECISION_FIXTURES or target in DECISION_FIXTURES or any(name in (start, target) for name in ("tinybrain-sd-probe", "tinybrain-sd-sizes", "tinybrain-sd-edges", "tinybrain-sd-fresh", "tinybrain-sd-lean", "tinybrain-sd-bands", "tinybrain-sd-gap", "tinybrain-sd-concurrent", "tinybrain-rolling-range", "tinybrain-rolling-scale"))):
        overlap_operator()
    # Resolve this snapshot's wire registration before opening the console.
    # Some guests have dynamic terminals and correctly return an empty tuple.
    try:
        logs.terminals(target)
    except KeyError as exc:
        raise ValueError(f"missing terminal registration for {target}") from exc
    image = load_image(target, args.rom)
    fill_path = getattr(args, "fill", None)
    fill = None
    if fill_path is not None:
        if args.action != "capture":
            raise ValueError("--fill is only supported with capture")
        fill_data = getattr(args, "fill_data", None)
        fill = load_fill(json.loads(fill_path.read_text() if fill_data is None else fill_data), len(image))
        receipt["fill"] = dict(plan=str(fill_path), pieces=0, sectors=0, seconds=0.0, errors=[])
    layout_data = getattr(args, "reuse_layout_data", None)
    layout = json.loads(layout_data) if layout_data is not None else {}
    marks = reuse_mark_window(layout) if layout_data is not None else None
    if marks is not None and marks[0] < len(image):
        raise ValueError("reuse marks overlap the ROM image")
    validate_mark_disjoint(fill, marks)
    mailbox_data = getattr(args, "reuse_mailbox_data", None)
    mailbox = None
    if mailbox_data is not None:
        if args.action != "capture" or not args.after or fill is not None:
            raise ValueError("reuse mailbox requires capture after a completed receipt without fill")
        mailbox = load_reuse_mailbox(layout, mailbox_data, IMAGES[target], marks)
    receipt.update(start=start, start_zhash=IMAGES[start][1], rom_zhash=IMAGES[target][1],
                   rom_bytes=len(image), timeout_seconds=args.timeout,
                   serial_timeout_seconds=serial_timeout(start))
    out = args.out
    out.mkdir(exist_ok=False)

    def checkpoint(phase):
        receipt.update(phase=phase, updated_utc=utc())
        pending = out / "capture.pending"
        pending.write_text(json.dumps(receipt, indent=2) + "\n")
        pending.replace(out / "capture.json")

    wire = None
    checkpoint("lock")
    try:
        with (out / "usb.log").open("xb") as log, contextlib.ExitStack() as traces:
            # Skip the default second opener. Identify and require a matched
            # guest ping here, on the same locked serial link used for upload.
            # The guest clock starts after staging. Let the session watchdog
            # also cover reading the resident image, upload and full readback
            # at the same slow serial rate used by Wire.exchange.
            wire_budget = (IMAGES[start][0] + 2*len(image)) // WIRE_BYTES_PER_SECOND + 1
            if target in ("sd-range", "sd-table"):
                wire_budget += RANGE_TEXT_LIMIT // WIRE_BYTES_PER_SECOND + 1
            with session("Tensor64 Q8 " + target, wait_timeout=2, preflight_ping=False,
                         teardown_reboot=False, hold_timeout=args.timeout + 360 + wire_budget) as locked:
                checkpoint("port")
                if locked.port != "/dev/cu.usbserial-" + args.serial:
                    raise ValueError("unexpected physical console")
                with serial(locked.port, timeout=serial_timeout(start)) as link:
                    wire = Wire(link, log, target)
                    if getattr(args, "trace", False):
                        wire.trace = traces.enter_context((out / "trace.bin").open("xb"))
                    link.resync()
                    transition(wire, start, target, image, receipt, checkpoint, args.timeout,
                               fill=fill, marks=marks, mailbox=mailbox)
                checkpoint("release")
        if target in logs.ANSWER_ENDS:
            if target != "tinybrain-sd-trace":
                receipt["result"]["completed_sd_answer"] &= physical
            receipt["result"]["timing_usable"] &= physical
            if target == "tinybrain-answer-fast":
                receipt["result"]["fast_timing_usable"] &= physical
        if target in ("sol5-submit", "v6-attention", "v6-attention-append", "v6-attention-tiles", "v6-position-append",
                      "v6-consumer", "v6-consumer-stream",
                      "v6-scale-real", "v6-prefill-pair", "v6-early-router", "v6-router-layout",
                      "v6-router-hint", "haidass-acc-family"):
            receipt["result"]["timing_usable"] = physical
        if target in ("tinybrain-q4-bands", "tinybrain-staging", "tinybrain-stage-fast", "v6-consumer-pi", "v6-consumer-count",
                      "v6-head-stream", "v6-head-bounded",
                      "v6-head-scales", "v6-head-dual", "v6-bank-pi", "v6-signed-pi", "v6-body-scale",
                      "v6-head-pipeline", "v6-head-signed-stream", "v6-head-sd",
                      "v6-activation-carry", "v6-hint-landing", "v6-split-checkpoint",
                      "v6-logical-order", "v6-rank-transition", "v6-k3-stripe", "v6-k3-color",
                      "v6-qkv-train", "v6-qkv-train-scheduled", "v6-qkv-owned", "v6-qkv-layer",
                      "v6-qkv-wide", "v6-qkv-reduce", "v6-qkv-context", "v6-qkv-distribution",
                      "v6-qkv-concurrent", "v6-gate48",
                      "v6-value-q8", "v6-value-multi", "v6-value-decode", "v6-value-ordered",
                      "v6-value-pipeline", "v6-value-block", "v6-value-exact32", "v6-value-prompt", "v6-value-exact-pair",
                      "v6-value-rsp", "v6-value-a12", "haidass-acc", "haidass-acc-active",
                      "haidass-prefix-row", "haidass-prefix-panel", "haidass-qkv-reuse", "haidass-row-pair",
                      "haidass-pair-active", "haidass-gate-sweep", "haidass-consecutive-gate",
                      "haidass-pi-reissue", "haidass-vocab-window", "haidass-vocab-pipeline",
                      "haidass-vocab-sum", "haidass-h6-window"):
            receipt["result"]["timing_usable"] &= physical
        receipt.update(status="complete", evidence=mode + "-capture")
        checkpoint("done")
    except BaseException as exc:
        receipt.update(status="failed", state="unverified" if wire is None else "unresolved",
                       error=f"{type(exc).__name__}: {exc}")
        if (isinstance(exc, TimeoutError) and receipt["phase"] == "capture"
                and wire is not None and hasattr(wire.link, "capture_timeout_info")):
            receipt["usb_timeout"] = wire.link.capture_timeout_info()
        if (target in ("tinybrain-inventory", "tinybrain-paths") and wire is not None and receipt["phase"] == "capture"
                and receipt["error"] == "ValueError: wrong or unsuccessful guest terminal"):
            receipt["failed_log_zhash"] = digest(bytes(wire.text))
        checkpoint(receipt["phase"])
        raise
    finally:
        if wire:
            receipt["other_debug_packets"] = wire.other_packets
            receipt["nontext_type_bytes"] = wire.debug_types
            checkpoint(receipt["phase"])
    return receipt


def main(argv=None, *, source_revision=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    replay = sub.add_parser("replay", help="offline only, no device or lock")
    replay.add_argument("fixture", choices=logs.TERMINALS.keys() | logs.JOINT_FRESH_AUX_TAGS.keys() | logs.PLAIN_GUESTS.keys() | {"generic-plain"})
    replay.add_argument("log", help="recorded USB text, or - for a local stream")
    replay.add_argument("--rom", type=Path, help="also check the local operator image")
    replay.add_argument("--zhash", help="generic image full zhash")
    replay.add_argument("--end-prefix", help="generic guest terminal prefix")
    replay.add_argument("--diagnose-splits", action="store_true",
                        help="report a rejected reducer's timer residuals without accepting them")
    for action in ("capture", "restore"):
        command = sub.add_parser(action, help="operator only, requires separate authorization")
        if action == "capture":
            command.add_argument("fixture", choices=sorted((set(IMAGES) - {"idle"}) | {"generic-plain"}))
        else:
            command.set_defaults(fixture="idle")
        prior = command.add_mutually_exclusive_group(required=action == "restore")
        prior.add_argument("--after", type=Path, help="completed preceding capture.json")
        prior.add_argument("--after-rejected-split", type=Path,
                           help="operator-reviewed, complete reducer terminal with rejected timing")
        prior.add_argument("--resume-staged", type=Path,
                           help="reviewed readback timeout before boot, verify in place without upload")
        if action == "capture":
            prior.add_argument("--resume-silent-boot", "--resume-silent-mixed",
                               type=Path, dest="resume_silent_mixed",
                               help="reviewed empty mixed-PI or checkpoint timeout, recheck and boot in place")
        else:
            command.set_defaults(resume_silent_mixed=None)
            prior.add_argument("--after-consumer-accounting", type=Path,
                               help="idle only after the reviewed V6P accounting rejection")
            prior.add_argument("--after-rejected-guest", "--after-scatter-watch", type=Path,
                               help="idle only after a specific reviewed failure matched by exact USB log")
            prior.add_argument("--after-handoff-layout", type=Path,
                               help="return to idle after replaying the reviewed handoff page ordering")
            prior.add_argument("--after-verify-timeout", type=Path,
                               help="idle only after guest completion and host SRAM digest timeout")
            prior.add_argument("--after-silent-checkpoint", type=Path,
                               help="return to idle after reviewed second checkpoint screenshot timeout")
        command.add_argument("--zhash", help="generic image full zhash")
        command.add_argument("--end-prefix", help="generic guest terminal prefix")
        command.add_argument("--serial", required=True)
        command.add_argument("--rom", required=True, type=Path)
        command.add_argument("--out", required=True, type=Path, help="new evidence directory")
        command.add_argument("--timeout", type=int, choices=range(1, 28801), metavar="SECONDS", default=60)
        command.add_argument("--reuse-layout-data", help=argparse.SUPPRESS)
        command.add_argument("--trace", action="store_true", help="also save the cartridge record page to trace.bin while a plain guest runs")
        if action == "capture":
            command.add_argument("--fill", type=Path, help="read SD sectors into ROM SDRAM before warm boot")
            command.add_argument("--fill-data", help=argparse.SUPPRESS)
            command.add_argument("--reuse-mailbox-data", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if getattr(args, "fill_data", None) is not None and args.fill is None:
        parser.error("--fill-data requires --fill")
    if args.fixture == "generic-plain":
        if not args.rom or not args.zhash or not re.fullmatch(r"[0-9a-f]{64}", args.zhash):
            parser.error("generic-plain requires --rom and a full lowercase --zhash")
        if not args.end_prefix or not re.fullmatch(r"[A-Za-z0-9_,=-]{1,96}", args.end_prefix):
            parser.error("generic-plain requires a printable --end-prefix")
        if not 0 < args.rom.stat().st_size <= GENERIC_ROM_LIMIT:
            parser.error("generic ROM size outside supported window")
        IMAGES[args.fixture] = (args.rom.stat().st_size, args.zhash)
        logs.GENERIC_PREFIX = args.end_prefix
    # V6QX and V6QD run an untimed scalar oracle before each of 46 or 84 cases.
    limit = 1800 if args.fixture in logs.ANSWER_ENDS else {
        "tinybrain-joint-whole-v6-lookahead": 28800,
        "tinybrain-joint-whole-v6-qi": 28800,
        "tinybrain-joint-whole-v6-sd": 28800,
        "tinybrain-joint-whole-v6-both": 28800,
        "tinybrain-joint-whole-v6-cost": 28800,
        "tinybrain-joint-whole-v6-controller-cost": 28800,
        "tinybrain-joint-whole-v6-controller-pair": 28800,
        "tinybrain-joint-whole-v6-q6sched": 28800,
        "tinybrain-joint-whole-v6-phase800": 28800,
        "tinybrain-joint-whole-v6-sdwait": 28800,
        "tinybrain-joint-whole-v6-q6equal": 28800,
        "tinybrain-joint-whole-v6-imem-dma": 28800,
        "tinybrain-joint-whole-v6-imem-pair": 28800,
        "tinybrain-joint-whole-v6-full-pair": 28800,
        "tinybrain-joint-whole-v6-token-control": 28800,
        "tinybrain-joint-whole-v6-token-rebind": 28800,
        "tinybrain-joint-whole-v6-token-matrixctl": 28800,
        "tinybrain-joint-whole-v6-token-matrix": 28800,
        "tinybrain-joint-whole-v6-token-voctl": 28800,
        "tinybrain-joint-whole-v6-token-vo": 28800,
        "tinybrain-joint-whole-v6-token-bankctl": 28800,
        "tinybrain-joint-whole-v6-token-bank": 28800,
        "tinybrain-joint-whole-v6-token-fourctl": 28800,
        "tinybrain-joint-whole-v6-token-four": 28800,
        "tinybrain-joint-whole-v6-token-vo-b10": 28800,
        "tinybrain-joint-whole-v6-token-vo-b10-off": 28800,
        "tinybrain-joint-whole-v6-token-vo-off": 28800,
        "tinybrain-joint-whole-v6-token-sdctl": 28800,
        "tinybrain-joint-whole-v6-token-sdplan": 28800,
        "tinybrain-joint-whole-v6-token-partial": 28800,
        "tinybrain-joint-whole-v6-token-costctl": 28800,
        "tinybrain-joint-whole-v6-token-costpartial": 28800,
        "tinybrain-joint-whole-v6-q4w": 28800,
        "tinybrain-joint-whole-v6-qi-pair": 28800,
        "tinybrain-joint-whole-v6-events": 28800,
        "tinybrain-joint-whole-v6-events-wide": 28800,
        "tinybrain-joint-whole-v6-q6d": 28800,
        "tinybrain-joint-whole-v6-q6d-control": 28800,
        "tinybrain-joint-whole-v6-q6d-events": 28800,
        "tinybrain-joint-whole-v6-q6d-control-events": 28800,
        "tinybrain-joint-whole-v6-queue4": 28800,
        "tinybrain-joint-whole-v6-queue8": 28800,
        "tinybrain-joint-whole-v6-queuepair4": 28800,
        "tinybrain-joint-whole-v6-queuepair8": 28800,
        "tinybrain-joint-whole-v6-q6dqueue4": 28800,
        "tinybrain-joint-whole-v6-q6dqueue8": 28800,
        "tinybrain-joint-whole-v6-b10-retain32": 28800,
        "tinybrain-joint-whole-v6-b10-retain48": 28800,
        "tinybrain-joint-whole-v6-b10-common32": 28800,
        "tinybrain-joint-whole-v6-b10-common48": 28800,
        "tinybrain-joint-whole-v6-q6dt4-base": 28800,
        "tinybrain-joint-whole-v6-q6dt4-attn": 28800,
        "tinybrain-joint-whole-v6-q6dt4-expert": 28800,
        "tinybrain-joint-whole-v6-q6dt4-both": 28800,
        "tinybrain-joint-whole-v6-q6dv-a": 28800,
        "tinybrain-joint-whole-v6-q6dv-b": 28800,
        "tinybrain-joint-whole-v6-q6dv-c": 28800,
        "tinybrain-joint-whole-v6-q6dvc-base": 28800,
        "tinybrain-joint-whole-v6-q6dvc-both": 28800,
        "tinybrain-joint-whole-v6-choosev-full": 28800,
        "tinybrain-joint-whole-v6-choosev-limited": 28800,
        "tinybrain-joint-whole-v6-choosev-arenaf": 28800,
        "tinybrain-joint-whole-v6-choosev-arenap": 28800,
        "tinybrain-joint-whole-v6-b18-common32": 28800,
        "tinybrain-joint-whole-v6-b18-common48": 28800,
        "tinybrain-joint-whole-v6-q6dt5x8": 28800,
        "tinybrain-joint-whole-v6-q6dt5x16": 28800,
        "tinybrain-joint-whole-v6-q6dshift0": 28800,
        "tinybrain-joint-whole-v6-q6dshift128": 28800,
        "tinybrain-router-choice-b10-cpu": 28800,
        "tinybrain-router-choice-b10-selected": 28800,
        "tinybrain-q6d-apcpu": 28800,
        "tinybrain-q6d-aprsp": 28800,
        "tinybrain-router-choice-fold-cpu": 28800,
        "tinybrain-router-choice-fold-selected": 28800,
        "tinybrain-router-prep-profile": 28800,
        "tinybrain-router-prep-make": 28800,
        "tinybrain-router-prep-dual": 28800,
        "tinybrain-router-prep-attn6": 28800,
        "tinybrain-router-prep-pack6": 28800,
        "tinybrain-sw-placement-conflict2": 28800,
        "tinybrain-sw-placement-clear2": 28800,
        "tinybrain-router-prep-copy": 28800,
        "tinybrain-router-prep-view": 28800,
        "tinybrain-router-prep-view-dual": 28800,
        "tinybrain-router-ordinary-view": 28800,
        "tinybrain-router-ordinary-copy": 28800,
        "tinybrain-router-b18-conflict": 28800,
        "tinybrain-router-b18-clear": 28800,
        "tinybrain-router-b18-hold460": 28800,
        "tinybrain-router-b18-loop340": 28800,
        "tinybrain-router-b18-loop440": 28800,
        "tinybrain-router-b18-empty540": 28800,
        "tinybrain-router-b18-early0": 28800,
        "tinybrain-router-b18-early800": 28800,
        "tinybrain-router-prep-op6": 28800,
        "tinybrain-router-prep-cross": 28800,
        "tinybrain-router-prep-cross-off": 28800,
        "tinybrain-router-q6h-ordinary": 28800,
        "tinybrain-router-q6h-resident": 28800,
        "tinybrain-router-b18-jv000": 28800,
        "tinybrain-joint-whole-v6-q6d-b42": 28800,
        "tinybrain-joint-whole-v6-q6d-b50": 28800,
        "tinybrain-joint-whole-v6-q6d-b50-serial-head": 28800,
        "tinybrain-joint-whole-v6-q6d-b50-dense-view": 28800,
        "tinybrain-joint-whole-v6-q6d-b50-dense-keep": 28800,
        "tinybrain-joint-whole-v6-q6d-b42-clock": 28800,
        "tinybrain-joint-whole-v6-q6d-b42-head": 28800,
        "tinybrain-joint-whole-v6-q6d-b42-probe": 28800,
        "tinybrain-router-b18-rh048": 28800,
        "tinybrain-router-b18-rh108": 28800,
        "tinybrain-router-b18-serial700": 28800,
        "tinybrain-router-b18-serial0": 28800,
        "tinybrain-router-prep-view-down": 28800,
        "tinybrain-router-prep-view-down-cpu": 28800,
        "tinybrain-router-first-down": 28800,
        "tinybrain-router-first-down-cpu": 28800,
        "tinybrain-router-gate-shadow": 28800,
        "tinybrain-router-gate-cpu": 28800,
        "tinybrain-router-gate-rsp": 28800,
        "tinybrain-router-prep-pi6": 28800,
        "tinybrain-router-prep-cpu": 28800,
        "tinybrain-router-prep-selected": 28800,
        "tinybrain-router-choice-b18-cpu": 28800,
        "tinybrain-router-choice-b18-selected": 28800,
        "tinybrain-qw-handoff-700": 28800,
        "tinybrain-qw-handoff-zero": 28800,
        "tinybrain-router-choice-b10-auto": 28800,
        "tinybrain-router-b10-view": 28800,
        "tinybrain-router-b10-copy": 28800,
        "tinybrain-router-b10-conflict": 28800,
        "tinybrain-router-b10-clear": 28800,
        "tinybrain-router-b10-prior32": 28800,
        "tinybrain-router-b10-prior33": 28800,
        "tinybrain-router-prefill-control": 28800,
        "tinybrain-router-prefill-active": 28800,
        "tinybrain-joint-whole-v6-q6dfull4": 28800,
        "tinybrain-joint-whole-v6-q6dfull8": 28800,
        "tinybrain-joint-whole-v6-q6dqueue4-events": 28800,
        "tinybrain-joint-whole-v6-q6dqueue8-events": 28800,
        "tinybrain-joint-whole-v6-q6dfold27-four": 28800,
        "tinybrain-joint-whole-v6-q6dfold27-eight": 28800,
        "tinybrain-joint-whole-v6-prompt33-first1": 28800,
        "tinybrain-joint-whole-v6-prompt33-first32": 28800,
        "tinybrain-joint-whole-v6-prompt33-word1": 28800,
        "tinybrain-prompt33-ready16": 28800,
        "tinybrain-prompt33-ready32": 28800,
        "tinybrain-prompt33-totals16": 28800,
        "tinybrain-prompt33-totals32": 28800,
        "tinybrain-joint-whole-v6-prompt33-word16": 28800,
        "tinybrain-joint-whole-v6-prompt33-word32": 28800,
        "tinybrain-joint-whole-v6-q4wqueue4-events": 28800,
        "tinybrain-joint-whole-v6-q4wqueue8-events": 28800,
        "tinybrain-joint-whole-v6-bank2": 28800,
        "tinybrain-joint-whole-v6-bank3": 28800,
        "tinybrain-joint-whole-v6-observed": 28800,
        "tinybrain-joint-whole-v6-rebound": 28800,
        "tinybrain-joint-whole-v6-split": 28800,
        "tinybrain-joint-whole-v6-strict": 28800,
        "tinybrain-joint-whole-v6-cold": 28800,
        "tinybrain-joint-whole-v6": 28800,
        "tinybrain-joint-decision-domain-280": 28800,
        "tinybrain-joint-decision-domain-700": 28800,
        "tinybrain-rolling-range": 28800,
        "tinybrain-rolling-scale": 28800,
        "tinybrain-sd-probe": 300,
        "tinybrain-sd-sizes": 300,
        "tinybrain-sd-edges": 300,
        "tinybrain-sd-fresh": 300,
        "tinybrain-sd-lean": 300,
        "tinybrain-sd-bands": 300,
        "tinybrain-sd-gap": 300,
        "tinybrain-sd-concurrent": 300,
        "tinybrain-staged-native": 28800,
        "tinybrain-staged-direct": 28800,
        "tinybrain-staged-mixed": 28800,
        "tinybrain-staged-mixed-direct": 28800,
        "tinybrain-staged-mixed-trace": 28800,
        "tinybrain-staged-mixed-head": 28800,
        "tinybrain-staged-mixed-all": 28800,
        "tinybrain-staged-three": 28800,
        "tinybrain-staged-resident": 28800,
        "tinybrain-staged-resident-attention": 28800,
        "tinybrain-staged-resident-expert": 28800,
        "tinybrain-staged-resident-frequency": 28800,
        "tinybrain-staged-resident-sigmoid": 28800,
        "tinybrain-planned-resident": 28800,
        "tinybrain-live-resident": 28800,
        "tinybrain-live-cold": 28800,
        "tinybrain-live-slots": 28800,
        "tinybrain-fixed-slots": 28800,
        "tinybrain-ahead-active": 28800,
        "tinybrain-ahead-serial": 28800,
        "tinybrain-down-active": 28800,
        "tinybrain-down-serial": 28800,
        "tinybrain-head-pi-active": 28800,
        "tinybrain-head-pi-serial": 28800,
        "tinybrain-joint-guest": 28800,
        "tinybrain-joint-placement": 28800,
        "tinybrain-joint-exchange": 28800,
        "tinybrain-joint-fill": 28800,
        "tinybrain-joint-b10-moved": 28800,
        "tinybrain-joint-b10-fixed": 28800,
        "tinybrain-joint-b10-early": 28800,
        "tinybrain-joint-attention-active": 28800,
        "tinybrain-joint-attention-serial": 28800,
        "tinybrain-joint-address-clock-control": 28800,
        "tinybrain-joint-address-clock-selected": 28800,
        "tinybrain-joint-pages-control": 28800,
        "tinybrain-joint-pages-early": 28800,
        "tinybrain-pages-control": 28800,
        "tinybrain-pages-overlap": 28800,
        "tinybrain-joint-trace": 28800,
        "tinybrain-cache-range": 28800,
        "tinybrain-cache-index": 28800,
        "tinybrain-down-pages-control": 28800,
        "tinybrain-down-pages-early": 28800,
        "tinybrain-down-cache-range": 28800,
        "tinybrain-down-cache-index": 28800,
        "tinybrain-down-cache-whole": 28800,
        "tinybrain-down-cache-scale": 28800,
        "tinybrain-strip-cache-whole": 28800,
        "tinybrain-strip-cache-scale": 28800,
        "tinybrain-strip-stock": 28800,
        "tinybrain-strip-strip": 28800,
        "tinybrain-joint-ring-serial": 28800,
        "tinybrain-joint-ring-rolling": 28800,
        "tinybrain-joint-mixed-issue-control": 28800,
        "tinybrain-joint-mixed-issue-selected": 28800,
        "tinybrain-joint-session": 28800,
        "tinybrain-joint-decision-single": 28800,
        "tinybrain-joint-decision-two": 28800,
        "tinybrain-expert-pi-serial": 28800,
        "tinybrain-expert-pi-active": 28800,
        "tinybrain-joint-carry": 28800,
        "tinybrain-joint-homes": 28800,
        "tinybrain-compiled-resident": 28800,
        "tinybrain-staged-resident-b10": 28800,
        "tinybrain-staged-resident-b10-frequency": 28800,
        "tinybrain-staged-route": 28800,
        "sd-rank-watch": 480, "pi-scatter": 480, "v6-qkv-context": 480,
        "v6-qkv-distribution": 600,
        "generic-plain": 3600}.get(args.fixture, 300)
    if getattr(args, "timeout", 0) > limit:
        parser.error(f"deadline above {limit} seconds unavailable for {args.fixture}")
    if args.action == "replay":
        if args.fixture in DECISION_FIXTURES - logs.PLAIN_GUESTS.keys() and not args.rom:
            parser.error("decision replay requires --rom")
        if args.rom:
            if args.fixture not in IMAGES:
                parser.error("no operator image registered for this fixture")
            load_image(args.fixture, args.rom)
        data = sys.stdin.buffer.read() if args.log == "-" else Path(args.log).read_bytes()
        result = verify_log(args.fixture, data, rom_zhash=IMAGES[args.fixture][1] if args.rom or args.fixture in logs.PLAIN_GUESTS else None, diagnose_splits=args.diagnose_splits)
        print(json.dumps({"evidence": "offline-replay", "result": result}, indent=2))
        return
    if not re.fullmatch("SC64[A-Za-z0-9]+", args.serial):
        parser.error("expected the authorized SC64 serial")
    # These modules perform real operations only in an operator invocation.
    import sc64_live
    import sc64_lock
    sc64_live.guard()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    class CaptureSerial(CaptureReads, sc64_live.RawSC64Serial):
        pass

    receipt = run(args, session=sc64_lock.sc64_session, serial=CaptureSerial,
                  revision={"transport": revision, "runner": source_revision or revision},
                  physical=True)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
