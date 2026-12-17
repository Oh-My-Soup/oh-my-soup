TOOLS={{ tools | join(",") }}
DEVICES={% for tool in xdevTools %}{{ "," if not loop.first }}{{ tool.name }}={{ tool.summary }}{% endfor %}
COMMANDS={% for command in mountedCommands %}{{ "," if not loop.first }}{{ command.name }}={{ command.summary }}{% endfor %}
DOCS={{ xdevDocs }}{{ toolCommandDocs }}
{% if computerEnabled %}COMPUTER=enabled{% else %}COMPUTER=disabled{% endif %}
