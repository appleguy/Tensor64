## Provider price and operating-terms ledger

The report keeps a short price snapshot. This expanded ledger preserves the matching billing, access, data-center, storage/egress, and verification caveats. Rates were checked 2026-10-24 and may change. Provider prices and documented terms are **REPORTED**; per-GPU conversions are **ANALYTIC**; missing prices/access terms and dynamic or stale values are **HYPOTHESIS**.

| Provider / offer type | Public GPU rate(s) relevant here | Billing, SSH, storage/network, and fit |
|---|---|---|
| RunPod [S01–S06] | Captured price-page set: A5000 $0.27; L4 $0.59; 3090 $0.50; 4090 $0.89; A6000 $0.59; L40S $1.09; PRO 6000 $2.49; A100 80 GB $1.79. A100 40 GB / PRO 5000: NR. | Page has Community/Secure selector; text capture doesn't reveal selected state—confirm Secure live. Per-second compute; at least 1 h credit. Secure TCP by default. Disk/volume fees; no transfer fee listed. Secure A5000 unavailable in local check at 10/24 14:40. |
| RunPod Community [L1] | Local dated rates: 4090 $0.34, 3090 $0.22, A6000 $0.33, PRO5000 Blackwell $0.82.* | Peer hosts, no uptime warranty. SSH/public-IP mapping varied; image pull/CUDA/speed failures dominated our sample. |
| Vast.ai [S07–S10] | Live marketplace. Current Verified + Secure price not captured; earlier “from” snapshot: 4090 $0.14, 3090 $0.12, A100 80 GB $0.40, L40S $0.42.* | Per-second active rental; stopped storage and per-byte bandwidth fees. Email + card verification. SSH/copy depends on host ports. Verified hosts are manually tested; Secure filters trusted data centers; partner certifications are encouraged, not mandatory. |
| TensorDock [S11–S13] | Public page: 4090 $0.35, 3090 $0.20, A6000 $0.45, L40 $0.95, A100 80 GB PCIe $1.50 / SXM $1.80.* | Page is dated 2024-07-24, so current rates unverified. Spot may be reclaimed; storage separate; SSH requires port 22 forwarding. |
| Lambda [S14–S16] | A10 24 GB $1.29; A6000 $1.09; A100 40 GB $1.99; A100 80 GB $2.79. | One-minute billing. Filesystems bill while existing, even unmounted; no ingress/egress fee for filesystems. Requires card and makes refundable $10 authorization. |
| Hyperstack [S17–S19] | A6000 $0.50; L40 $1.00; A100 80 GB $1.35. Spot: $0.40 / $0.80 / $1.08. | Per-minute billing, no bandwidth fee. Public IP + shared storage separate. Stopped VMs keep billing; hibernation stops GPU but retained data/IP bill. Spot reclaimable. Card via Stripe. |
| Verda / DataCrunch [S20–S23] | A6000 $0.788 / spot $0.394; A100 40 GB $1.561 / $0.7805; A100 80 GB $2.149 / $1.075; L40S $1.809 / $0.9045; PRO6000 $2.517 / $1.259. | SSH keys. On-demand prepaid 10-minute increments; unused time refunded next billing period. Spot may be evicted without warning. Attached storage must share location; storage/egress rates not verified here. |
| Paperspace / DigitalOcean [S26] | A5000 $1.38; A6000 $1.89; A100 $1.15 shown with 8× option.* | **HYPOTHESIS:** A100 single-GPU availability, current egress/storage, SSH, minimum billing and KYC were not established from the opened pricing page. |
| CoreWeave [S27] | L40S 8-GPU node $18/h = $2.25/GPU-h; A100 80 GB 8-GPU node $21.60/h = $2.70/GPU-h. | Calculated per-GPU price; no one-GPU offer in displayed table. Data-center provider; minimum/storage/egress not assessed for this small job. |
| Crusoe [S28] | L40S $1.50/GPU-h; A100 80 GB variants around $2.00–$2.30/GPU-h.* | Hourly GPU instances. Persistent/shared/object storage: $0.08/$0.07/$0.06 per GiB-month. Variant/SSH/egress terms need deploy quote or docs. |
| OVHcloud [S32–S33] | Asia page, excl. VAT: L4 $0.91; L40S offers $1.69–$1.80; A100 80 GB $3.07. | VM with SSH-key path; table includes local storage and public network capacity; region changes price. Egress charge not verified. |
| Hetzner [S31] | GEX63 RTX PRO 6000 Blackwell Max-Q 96 GB: $1,199/month + $1,199 setup, excl. VAT. | Dedicated Europe server, not hourly/$40 fit. Provider says its own data centers are ISO 27001 certified. |
| Modal [S24] | L4 $0.7992/h; L40S $1.9512; A100 40 GB $2.0988 / 80 GB $2.4984; PRO6000 $3.0312 (converted from per-second). | Serverless container, not standard SSH VM. Volume $0.09/GiB-month; egress $0.04/GiB; Starter page lists 1 TiB/month included. |
| Salad [S25] | 4090 $0.16–$0.33/h across priority tiers. | Per-second containers on distributed GPUs; Lowest is most interruptible; allocation/download/cold start free. Salad Dedicated separately quoted; direct SSH VM not verified. |
| Together AI [S29–S30] | H100 $3.99/GPU-h (8–256 GPUs); H200 $5.99 (256–1,000); B200 $8.19 (256–1,000+); B300 $9.99 cluster offer. | Managed clusters, not one-GPU 24 GB VM. Serverless inference price is not comparable to training-hour rates. |
| Fluidstack [S34] | No public single-GPU hourly rate found. | Public site shows large AI-infrastructure positioning; self-serve SSH, minimum spend, KYC, egress not verified. |

\* **HYPOTHESIS (unverified/directional):** Vast values were from an earlier dynamic snapshot and were not visible on the current open; TensorDock rates are from a dated page; RunPod Community values are local dated host samples; Paperspace A100 card shows an 8× option; Crusoe exact SKU mapping needs a deploy quote. Do not use these as purchase quotes.

**Provider class:** **REPORTED** RunPod Community is peer-to-peer host capacity while Secure uses partner data centers with region/product variation [S03–S04]; Vast Verified hosts are manually tested while Secure filters trusted data centers, whose ISO/SOC certifications are encouraged but not required [S08]; Salad Community uses distributed idle GPU capacity and its dedicated offer is separately quoted [S25]; Hetzner identifies its own European ISO 27001 certified data centers [S31]. The other listed pages describe hosted GPU VMs, serverless containers, managed clusters, or AI infrastructure [S11–S34]. **HYPOTHESIS:** facility tier/certification for the specific quoted SKU and region was not established for most of those offers; ask the provider if that distinction matters.

**REPORTED onboarding evidence:** Vast requires verified email + card before test credit; Lambda requires card + refundable $10 authorization; RunPod is prepaid and documents KYC for crypto; Hyperstack lists card/Stripe. **HYPOTHESIS:** Verda account/card minimum, and KYC, minimum deposits, and support response terms for other listed providers were not established from opened public pages.

## Source register and open log

The list below is the audit/open log: **34 distinct provider-primary pages were opened** on 2026-10-24; locators identify the page section or relevant line range. Provider pages are self-reported evidence, not independent uptime tests.

| ID | Primary source URL | Locator / claim covered; accessed 2026-10-24 |
|---|---|---|
| S01 | [RunPod GPU pricing](https://www.runpod.io/pricing) | “Pods” GPU table, cloud/per-hour selectors, updated Oct. 8, 2026; lines 22–461. |
| S02 | [RunPod billing docs](https://github.com/runpod/docs/blob/main/accounts-billing/billing.mdx) | Credits, minimum balance, per-second charges, storage table, refunds/support; lines 194–295. |
| S03 | [RunPod Terms of Service](https://www.runpod.io/legal/terms-of-service) | “Community Features,” “Purchases and Payment”; updated Mar. 24, 2026. |
| S04 | [RunPod compliance and security](https://www.runpod.io/legal/compliance) | Security program / data-center partners / product and region coverage; lines 20–42. |
| S05 | [RunPod true SSH guide](https://www.runpod.io/blog/how-to-achieve-true-ssh-in-runpod) | Updated Oct. 19, 2026; Secure TCP default, compatible instances, templates, SSH. |
| S06 | [RunPod storage options](https://docs.runpod.io/pods/storage/types) | Persistence, costs, container/volume/network-volume behavior; lines 164–206. |
| S07 | [Vast live pricing](https://vast.ai/pricing) | On-demand / interruptible / reserved and dynamic rates; lines 39–91. |
| S08 | [Vast compliance](https://vast.ai/compliance) | Verified Hosts and Secure Cloud (trusted data-center) criteria; lines 61–135. |
| S09 | [Vast GPU rental FAQ](https://console.vast.ai/faq/) | Email/card verification, SSH, active/storage/bandwidth billing; lines 205–285. |
| S10 | [Vast live pricing guide](https://vast.ai/article/how-much-does-it-cost-to-rent-a-gpu-in-the-cloud-live-pricing-guide) | July 22, 2026; dynamic from/median table and market variation; lines 39–103. |
| S11 | [TensorDock GPU rates](https://www.tensordock.com/cloud-gpus.html) | Public GPU rate table; page carries July 24, 2024 update date. |
| S12 | [TensorDock Spot VMs](https://docs.tensordock.com/virtual-machines/spot-instances) | Spot/preemption and separate storage billing. |
| S13 | [TensorDock SSH guide](https://docs.tensordock.com/virtual-machines/how-to-ssh-into-your-instance) | Port 22 forwarding / SSH access. |
| S14 | [Lambda GPU instances](https://lambda.ai/instances) | On-demand GPU table: A10/A6000/A100 price and specifications; lines 150–185. |
| S15 | [Lambda billing overview](https://docs.lambda.ai/public-cloud/billing/) | One-minute instance billing, filesystems, ingress/egress and refund credits; lines 150–181. |
| S16 | [Lambda billing setup](https://docs.lambda.ai/public-cloud/manage-billing/) | Card required and $10 refundable authorization; lines 154–163. |
| S17 | [Hyperstack GPU pricing](https://www.hyperstack.cloud/gpu-pricing) | On-demand/spot GPUs, bandwidth, minute billing, payment FAQ; lines 27–132, 254–280, 444–459. |
| S18 | [Hyperstack Spot VMs](https://www.hyperstack.cloud/spot-vms) | Spot reclaimability and interruption-tolerant use; lines 27–39. |
| S19 | [Hyperstack resource pricebook](https://docs.hyperstack.cloud/docs/billing/pricebook/) | Stopped/hibernated billing, IP/storage charges, spot and current-pricebook rules; lines 9–59. |
| S20 | [Verda GPU pricing](https://verda.com/pricing) | Public GPU prices and spot prices; A100/A6000/L40S/PRO6000 table, lines 120–140. |
| S21 | [Verda GPU-instance setup](https://docs.verda.com/cpu-and-gpu-instances/set-up-a-gpu-instance/) | Prepaid 10-minute increments, spot eviction, region-bound storage, SSH keys; lines 198–242. |
| S22 | [Verda pricing and billing](https://docs.verda.com/welcome-to-verda/pricing-and-billing/) | Pricing/billing, payments, low-balance and storage sections. |
| S23 | [Verda services overview](https://docs.verda.com/resources/services-overview/) | Product/service and instance categories. |
| S24 | [Modal pricing](https://modal.com/pricing) | Per-second GPU rate table, volume, network egress and Starter plan; lines 72–115. |
| S25 | [SaladCloud pricing](https://salad.com/pricing/) | Per-second GPU priority tiers, 4090 price, interruption and dedicated offering; lines 42–80, 88–96. |
| S26 | [Paperspace / DigitalOcean pricing](https://www.paperspace.com/pricing?tab=gradient-plans) | A5000/A6000/A100 on-demand and multi-GPU options; lines 437–530. |
| S27 | [CoreWeave pricing](https://www.coreweave.com/pricing) | On-demand node/GPU count, L40S and A100 rates; lines 9–27, 985–1038. |
| S28 | [Crusoe Cloud pricing](https://www.crusoe.ai/cloud/pricing) | GPU on-demand/spot and persistent/shared/object storage; lines 81–174, 230–257. |
| S29 | [Together accelerated compute](https://www.together.ai/accelerated-compute) | H100/H200/B200/B300 per-GPU rate and minimum cluster scale; lines 31–75, 77–124, 289–305. |
| S30 | [Together pricing overview](https://www.together.ai/pricing) | Product taxonomy for serverless inference, GPU clusters, managed storage. |
| S31 | [Hetzner GEX63 announcement](https://www.hetzner.com/pressroom/hetzner-expands-gpu-portfolio-with-new-gex63-featuring-nvidia-rtx-pro-6000-blackwell-max-q/) | Oct. 6, 2026; GEX63 price, setup and data-center class; lines 27–44. |
| S32 | [OVHcloud Public Cloud prices](https://www.ovhcloud.com/asia/public-cloud/prices/) | GPU instance table, hourly price excluding VAT and network/storage; lines 1935–1960. |
| S33 | [OVHcloud instance setup and connection](https://docs.ovhcloud.com/en/guides/public-cloud/compute/getting-started) | Public Cloud instance setup and remote access / SSH-key path. |
| S34 | [Fluidstack public site](https://fluidstack.io/) | Public product positioning; no single-GPU public rate surfaced on opened page. |

### Local evidence source

| ID | Source | Locator |
|---|---|---|
| L1 | [Tensor64 RunPod Community skill](../../../.agents/skills/runpod-community-pods/SKILL.md) and [issue note](../2026-10-23_runpod_community_pod_issues_v1.md) | “Measured yield,” “Driver outcome tally,” “Updates 10-24,” and “Consolidated outcome table”; local RunPod driver logs and account billing as cited there. Accessed 2026-10-24. |
