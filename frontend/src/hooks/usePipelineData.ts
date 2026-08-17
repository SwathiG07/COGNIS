import { useQuery } from '@tanstack/react-query';
import { apiClient, ModelResult, RunEvent, TransformationAudit } from '../lib/api-client';

export function useRunStatus(runId: string | null) {
  return useQuery({
    queryKey: ['pipeline', runId, 'status'],
    queryFn: () => apiClient.get<{ status: string; run_id: string }>(`/pipelines/${runId}`),
    enabled: !!runId,
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      return status === 'running' || status === 'pending' ? 2000 : false;
    },
  });
}

export function useBestModel(runId: string | null, status: string | undefined) {
  return useQuery({
    queryKey: ['pipeline', runId, 'best-model'],
    queryFn: () => apiClient.get<ModelResult>(`/pipelines/${runId}/best-model`),
    enabled: !!runId && (status === 'completed' || status === 'partial_success'),
  });
}

export function useRunEvents(runId: string | null, status: string | undefined) {
  return useQuery({
    queryKey: ['pipeline', runId, 'events'],
    queryFn: () => apiClient.get<RunEvent[]>(`/pipelines/${runId}/events`),
    enabled: !!runId,
    refetchInterval: () => {
      return status === 'running' || status === 'pending' ? 2000 : false;
    },
  });
}

export function usePreprocessingAudit(runId: string | null, status: string | undefined) {
  return useQuery({
    queryKey: ['pipeline', runId, 'preprocessing-audit'],
    queryFn: () => apiClient.get<TransformationAudit>(`/pipelines/${runId}/preprocessing-audit`),
    enabled: !!runId && (status === 'completed' || status === 'partial_success'),
  });
}

export function useFeatureImportance(runId: string | null, status: string | undefined) {
  return useQuery({
    queryKey: ['pipeline', runId, 'feature-importance'],
    queryFn: () => apiClient.get<any[]>(`/pipelines/${runId}/feature-importance`),
    enabled: !!runId && (status === 'completed' || status === 'partial_success'),
  });
}

export function useConsultation(runId: string | null, status: string | undefined) {
  return useQuery({
    queryKey: ['pipeline', runId, 'consultation'],
    queryFn: () => apiClient.get<any>(`/pipelines/${runId}/consultation`),
    enabled: !!runId && (status === 'completed' || status === 'partial_success'),
  });
}

export function useExecutiveSummary(runId: string | null, status: string | undefined) {
  return useQuery({
    queryKey: ['pipeline', runId, 'executive-summary'],
    queryFn: () => apiClient.get<any>(`/pipelines/${runId}/executive-summary`),
    enabled: !!runId && (status === 'completed' || status === 'partial_success'),
  });
}

