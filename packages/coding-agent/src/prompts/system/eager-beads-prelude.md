<system-reminder>
{% if forced %}Before substantive work, call `{{toolRefs.beads}}` first to prime and inspect durable Beads work.{% else %}Before choosing substantive work, prime and inspect durable Beads work with `{{toolRefs.beads}}`.{% endif %}
{% if hasClaims %}
This session currently holds:
{% for claim in claims %}
- `{{claim.id}}` — {{claim.title}}
{% endfor %}
{% endif %}
</system-reminder>
