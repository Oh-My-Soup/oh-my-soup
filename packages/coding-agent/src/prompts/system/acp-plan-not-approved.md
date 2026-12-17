{% if noForm %}
Plan approval needs a client that can show a confirmation form, and this client cannot.{% if stillPlanning %} Plan mode stays on.{% endif %} Do not {% if proposeDevice %}write to `xd://propose`{% else %}call propose{% endif %} again. Show the plan to the user in your reply, and ask them to switch the session to Default mode in the client to start implementation.
{% else %}
Plan refinement requested. Update the plan file, then submit {{title}} {% if proposeDevice %}by writing it to `xd://propose`{% else %}with `propose`{% endif %} again when ready.
{% endif %}
