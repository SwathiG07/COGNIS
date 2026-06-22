export class APIError extends Error {
  public status: number;
  public data: any;

  constructor(message: string, status: number, data?: any) {
    super(message);
    this.name = "APIError";
    this.status = status;
    this.data = data;
  }
}

const BASE_URL = "http://localhost:8000/api/v1";

async function fetchWithTimeout(resource: string, options: RequestInit & { timeout?: number } = {}) {
  const { timeout = 30000 } = options;
  
  const controller = new AbortController();
  const id = setTimeout(() => controller.abort(), timeout);

  const response = await fetch(resource, {
    ...options,
    signal: controller.signal  
  });
  clearTimeout(id);

  return response;
}

export const apiClient = {
  async get<T>(path: string, options?: RequestInit): Promise<T> {
    const res = await fetchWithTimeout(`${BASE_URL}${path}`, {
      ...options,
      method: "GET",
    });
    
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new APIError(errData.detail || `Failed with status ${res.status}`, res.status, errData);
    }
    
    return res.json();
  },

  async post<T>(path: string, body?: any, isFormData = false, options?: RequestInit): Promise<T> {
    const res = await fetchWithTimeout(`${BASE_URL}${path}`, {
      ...options,
      method: "POST",
      headers: isFormData ? options?.headers : { "Content-Type": "application/json", ...options?.headers },
      body: isFormData ? body : (body ? JSON.stringify(body) : undefined),
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new APIError(errData.detail || `Failed with status ${res.status}`, res.status, errData);
    }
    
    return res.json();
  }
};
