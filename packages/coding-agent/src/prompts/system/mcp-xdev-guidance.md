## MCP Tool Routes

{% if tools %}
Execute each mounted tool: write JSON arguments to its path.{% if hasCatalogOnlyTools %} Paths with a summary: read for docs + JSON schema before first use.{% endif %}
{% for tool in tools %}
- {{ tool.mcpToolName }} → `{{ tool.path }}`{% if tool.summary %} — {{ tool.summary }}{% endif %}
{% endfor %}
{% endif %}
{% if hasOmittedTools %}
Additional mounted MCP tool mappings omitted: prompt bounded. Inspect `xd://` for exact current paths.
{% endif %}
