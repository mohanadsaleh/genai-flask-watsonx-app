from parser import (
    csv_parser,
    parse_csv_output,
    json_parser,
    parse_json_output,
    get_json_format_instructions
)


def test_comma_separated_list_parser():
    """CommaSeparatedListOutputParser should parse a comma-separated string into a list."""
    sample_text = "Python, JavaScript, C++, Java, Go"
    result = csv_parser.parse(sample_text)
    assert result == ["Python", "JavaScript", "C++", "Java", "Go"]

    # Test helper
    helper_result = parse_csv_output(sample_text)
    assert helper_result == ["Python", "JavaScript", "C++", "Java", "Go"]


def test_json_output_parser_format_instructions():
    """get_json_format_instructions should return schema formatting instructions containing AIResponse keys."""
    instructions = get_json_format_instructions()
    assert "summary" in instructions
    assert "sentiment" in instructions
    assert "response" in instructions


def test_parse_json_output():
    """parse_json_output should parse valid JSON text into a validated dictionary."""
    json_text = '{"summary": "Order issue", "sentiment": 40, "response": "We will help."}'
    result = parse_json_output(json_text)
    assert result["summary"] == "Order issue"
    assert result["sentiment"] == 40
    assert result["response"] == "We will help."
