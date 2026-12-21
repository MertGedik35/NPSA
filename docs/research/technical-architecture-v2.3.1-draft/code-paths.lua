-- Break long repository paths in the PDF without changing Markdown identifiers.
function Code(el)
  if FORMAT:match("latex") and el.text:match("^[%w_%.%-/]+$") and
     el.text:find("/", 1, true) and #el.text > 20 then
    return pandoc.RawInline("latex", "\\path{" .. el.text .. "}")
  end
end
