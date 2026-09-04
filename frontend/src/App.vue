<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { fetchCase, fetchCases, fetchStats, startInference, type CaseDetail, type CaseSummary, type DemoStats } from './api'

const families = ['', 'SD2', 'FLUX', 'Firefly', 'clean']
const sampleTypes = ['', 'positive', 'negative']
const maskTypes = ['', 'bbox', 'segm', 'none']
const stats = ref<DemoStats | null>(null)
const cases = ref<CaseSummary[]>([])
const selected = ref<CaseDetail | null>(null)
const family = ref('')
const sampleType = ref('')
const maskType = ref('')
const query = ref('')
const page = ref(1)
const pageSize = ref(20)
const total = ref(0)
const loading = ref(false)
const detailLoading = ref(false)
const error = ref('')
const jobMessage = ref('')

const totalPages = computed(() => Math.max(1, Math.ceil(total.value / pageSize.value)))
const selectedResult = computed(() => selected.value?.pipeline_result ?? {})
const detection = computed(() => selectedResult.value.detection ?? {})
const localization = computed(() => selectedResult.value.localization ?? {})
const attribution = computed(() => selectedResult.value.attribution ?? {})

async function loadDashboard() {
  stats.value = await fetchStats()
}

async function loadCases(nextPage = 1) {
  loading.value = true
  error.value = ''
  page.value = nextPage
  try {
    const result = await fetchCases({
      family: family.value,
      sample_type: sampleType.value,
      mask_type: maskType.value,
      q: query.value,
      page: page.value,
      page_size: pageSize.value,
    })
    cases.value = result.items
    total.value = result.total
    if (result.items.length > 0) {
      await selectCase(result.items[0].case_id)
    } else {
      selected.value = null
    }
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  } finally {
    loading.value = false
  }
}

async function selectCase(caseId: string) {
  detailLoading.value = true
  jobMessage.value = ''
  try {
    selected.value = await fetchCase(caseId)
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  } finally {
    detailLoading.value = false
  }
}

async function confirmCachedResult() {
  if (!selected.value) return
  const job = await startInference(selected.value.case_id)
  jobMessage.value = `${job.status}: ${job.message}`
}

function percent(value: number | undefined): string {
  if (typeof value !== 'number' || Number.isNaN(value)) return '-'
  return `${(value * 100).toFixed(1)}%`
}

function fixed(value: number | undefined): string {
  if (typeof value !== 'number' || Number.isNaN(value)) return '-'
  return value.toFixed(4)
}

type CaseLabelFields = Pick<CaseSummary, 'family_label' | 'sample_type' | 'generator_subtype' | 'mask_type'>

function normalizedLabel(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9]/g, '')
}

function sourceParts(item: CaseLabelFields): string[] {
  const parts: string[] = [item.family_label]
  if (normalizedLabel(item.family_label) !== normalizedLabel(item.generator_subtype)) {
    parts.push(item.generator_subtype)
  }
  parts.push(item.mask_type)
  return parts.filter(Boolean)
}

function caseTitle(item: CaseLabelFields): string {
  return sourceParts(item).join(' / ')
}

function caseMeta(item: CaseLabelFields): string {
  const parts: string[] = [item.sample_type]
  if (normalizedLabel(item.family_label) !== normalizedLabel(item.generator_subtype)) {
    parts.push(item.generator_subtype)
  }
  parts.push(item.mask_type)
  return parts.filter(Boolean).join(' / ')
}

function metricFromProbabilities(probabilities: Record<string, number> | undefined): string {
  if (!probabilities) return '-'
  return Object.entries(probabilities)
    .map(([label, value]) => `${label}: ${percent(value)}`)
    .join(' / ')
}

function hasAsset(name: string): boolean {
  return Boolean(selected.value?.assets?.[name])
}

onMounted(async () => {
  await loadDashboard()
  await loadCases(1)
})
</script>

<template>
  <main class="app">
    <header class="hero">
      <div>
        <p class="hero-platform">离线测评演示平台</p>
        <h1>AIGC 图像溯源系统</h1>
        <p class="subtitle">基于随机挑选的正负样本，展示篡改检测、篡改定位和生成源归因三阶段结果。</p>
      </div>
      <div class="hero-card">
        <span>案例总数</span>
        <strong>{{ stats?.total ?? '-' }}</strong>
      </div>
    </header>

    <section class="stats-grid" v-if="stats">
      <article class="stat-card">
        <span>平均检测置信度</span>
        <strong>{{ percent(stats.detection_probability.avg) }}</strong>
      </article>
      <article class="stat-card">
        <span>平均 IoU</span>
        <strong>{{ percent(stats.localization_iou.avg) }}</strong>
      </article>
      <article class="stat-card">
        <span>平均 Pixel F1</span>
        <strong>{{ percent(stats.localization_pixel_f1.avg) }}</strong>
      </article>
      <article class="stat-card">
        <span>平均归因置信度</span>
        <strong>{{ percent(stats.attribution_confidence.avg) }}</strong>
      </article>
    </section>

    <section class="workspace">
      <aside class="case-panel">
        <div class="panel-title">
          <h2>案例库</h2>
          <span>{{ total }} 个结果</span>
        </div>

        <div class="filters">
          <input v-model="query" placeholder="搜索 case 或 COCO ID" @keyup.enter="loadCases(1)" />
          <select v-model="family" @change="loadCases(1)">
            <option v-for="item in families" :key="item" :value="item">{{ item || '全部类别' }}</option>
          </select>
          <select v-model="sampleType" @change="loadCases(1)">
            <option v-for="item in sampleTypes" :key="item" :value="item">{{ item || '全部样本' }}</option>
          </select>
          <select v-model="maskType" @change="loadCases(1)">
            <option v-for="item in maskTypes" :key="item" :value="item">{{ item || '全部 mask' }}</option>
          </select>
          <button @click="loadCases(1)">筛选</button>
        </div>

        <p v-if="loading" class="muted">正在加载案例...</p>
        <p v-if="error" class="error">{{ error }}</p>

        <ul class="case-list">
          <li
            v-for="item in cases"
            :key="item.case_id"
            :class="{ active: selected?.case_id === item.case_id }"
            @click="selectCase(item.case_id)"
          >
            <div class="case-row">
              <strong>#{{ item.rank }} {{ item.family_label }}</strong>
              <span>{{ fixed(item.score) }}</span>
            </div>
            <div class="case-meta">{{ caseMeta(item) }}</div>
            <code>{{ item.case_id }}</code>
          </li>
        </ul>

        <div class="pager">
          <button :disabled="page <= 1" @click="loadCases(page - 1)">上一页</button>
          <span>{{ page }} / {{ totalPages }}</span>
          <button :disabled="page >= totalPages" @click="loadCases(page + 1)">下一页</button>
        </div>
      </aside>

      <section class="detail-panel" v-if="selected">
        <div class="detail-header">
          <div>
            <p class="eyebrow">Case {{ selected.case_id }}</p>
            <h2>{{ caseTitle(selected) }}</h2>
          </div>
          <button @click="confirmCachedResult">读取三阶段结果</button>
        </div>
        <p v-if="jobMessage" class="job">{{ jobMessage }}</p>
        <p v-if="detailLoading" class="muted">正在加载详情...</p>

        <div class="metric-grid">
          <article>
            <span>检测置信度</span>
            <strong>{{ percent(selected.detection_probability) }}</strong>
          </article>
          <article>
            <span>定位 IoU</span>
            <strong>{{ percent(selected.localization_iou) }}</strong>
          </article>
          <article>
            <span>Pixel F1</span>
            <strong>{{ percent(selected.localization_pixel_f1) }}</strong>
          </article>
          <article>
            <span>归因置信度</span>
            <strong>{{ percent(selected.attribution_confidence) }}</strong>
          </article>
        </div>

        <div class="image-grid">
          <figure v-if="hasAsset('image')">
            <img :src="selected.assets.image" alt="原图" />
            <figcaption>原图</figcaption>
          </figure>
          <figure v-if="hasAsset('gt_mask')">
            <img :src="selected.assets.gt_mask" alt="真值 mask" />
            <figcaption>真值 mask</figcaption>
          </figure>
          <figure v-if="hasAsset('stage1_heatmap')">
            <img :src="selected.assets.stage1_heatmap" alt="NFA 热力图" />
            <figcaption>阶段 1：NFA 热力图</figcaption>
          </figure>
          <figure v-if="hasAsset('stage2_probability_mask')">
            <img :src="selected.assets.stage2_probability_mask" alt="Mesorch 概率 mask" />
            <figcaption>阶段 2：Mesorch 概率 mask</figcaption>
          </figure>
          <figure v-if="hasAsset('stage2_binary_mask')">
            <img :src="selected.assets.stage2_binary_mask" alt="Mesorch 二值 mask" />
            <figcaption>阶段 2：Mesorch 二值 mask</figcaption>
          </figure>
          <figure v-if="hasAsset('stage2_overlay')">
            <img :src="selected.assets.stage2_overlay" alt="定位叠加图" />
            <figcaption>阶段 2：定位叠加图</figcaption>
          </figure>
        </div>

        <section class="stage-cards">
          <article>
            <h3>阶段 1：篡改检测</h3>
            <p>模型：{{ selected.model_versions.detection }}</p>
            <p>判定：{{ detection.is_tampered ? '篡改' : '未篡改' }}</p>
            <p>阈值：{{ percent(detection.threshold) }}</p>
          </article>
          <article v-if="selected.sample_type !== 'negative'">
            <h3>阶段 2：篡改定位</h3>
            <p>模型：{{ selected.model_versions.localization }}</p>
            <p>预测面积占比：{{ percent(localization.predicted_area_ratio) }}</p>
            <p>后处理版本：{{ localization.postprocess_version ?? '-' }}</p>
          </article>
          <article v-if="selected.sample_type !== 'negative'">
            <h3>阶段 3：生成源归因</h3>
            <p>模型：{{ selected.model_versions.attribution }}</p>
            <p>预测类别：{{ attribution.predicted_family ?? '-' }}</p>
            <p>类别概率：{{ metricFromProbabilities(attribution.class_probabilities) }}</p>
          </article>
        </section>
      </section>

      <section class="detail-panel empty" v-else>
        <h2>请选择一个案例</h2>
      </section>
    </section>
  </main>
</template>
