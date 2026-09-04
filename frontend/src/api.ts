export type FamilyLabel = 'SD2' | 'FLUX' | 'Firefly' | 'clean'
export type SampleType = 'positive' | 'negative'

export interface CaseSummary {
  rank: number
  case_id: string
  source_coco_id: string
  family_label: FamilyLabel
  sample_type: SampleType
  label: number
  generator_subtype: string
  mask_type: string
  score: number
  detection_probability: number
  localization_iou: number
  localization_pixel_f1: number
  attribution_confidence: number
}

export interface CasePage {
  items: CaseSummary[]
  total: number
  page: number
  page_size: number
}

export interface DemoStats {
  total: number
  families: Record<string, number>
  generator_subtypes: Record<string, number>
  mask_types: Record<string, number>
  thresholds: Record<string, number>
  sample_types: Record<string, number>
  score: MetricSummary
  detection_probability: MetricSummary
  localization_iou: MetricSummary
  localization_pixel_f1: MetricSummary
  attribution_confidence: MetricSummary
}

export interface MetricSummary {
  min: number
  avg: number
  max: number
}

export interface CaseDetail extends CaseSummary {
  assets: Record<string, string>
  model_versions: Record<string, string>
  pipeline_result: any
}

export interface CaseFilters {
  family?: string
  sample_type?: string
  generator_subtype?: string
  mask_type?: string
  q?: string
  page?: number
  page_size?: number
}

export async function fetchStats(): Promise<DemoStats> {
  return fetchJson('/api/stats')
}

export async function fetchCases(filters: CaseFilters = {}): Promise<CasePage> {
  const params = new URLSearchParams()
  for (const [key, value] of Object.entries(filters)) {
    if (value !== undefined && value !== '') params.set(key, String(value))
  }
  return fetchJson(`/api/cases?${params.toString()}`)
}

export async function fetchCase(caseId: string): Promise<CaseDetail> {
  return fetchJson(`/api/cases/${caseId}`)
}

export async function startInference(caseId: string): Promise<{ job_id: string; status: string; message: string; result: any }> {
  return fetchJson(`/api/cases/${caseId}/infer`, { method: 'POST' })
}

async function fetchJson<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, options)
  if (!response.ok) {
    const body = await response.text()
    throw new Error(`${response.status} ${response.statusText}: ${body}`)
  }
  return response.json()
}
