{{- define "heart-disease-api.fullname" -}}
{{ .Chart.Name }}
{{- end -}}

{{- define "heart-disease-api.labels" -}}
app: {{ include "heart-disease-api.fullname" . }}
{{- end -}}
