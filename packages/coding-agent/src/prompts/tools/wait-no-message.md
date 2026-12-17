No message within {{elapsed}}{% if peers %}; still running: {% for peer in peers sep ", " %}`{{peer}}`{% endfor %}{% if more %} (+{{more}} more){% endif %}{% endif %}.
{% if awaitedBy %}`{{awaitedBy}}` is blocked waiting on your result: ask it via `agent://{{awaitedBy}}` for what you need, or `yield`.{% elif peers %}Need something from one? Ask via `agent://<id>`.{% endif %}
