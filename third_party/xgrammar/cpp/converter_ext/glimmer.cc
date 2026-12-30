/*!
 * \file xgrammar/converter_ext/glimmer.cc
 * \brief Muse Glimmer XML parameter format. Written for NInfer-3090.
 */
#include "../json_schema_converter_ext.h"

namespace xgrammar {
namespace converter_ext {

XMLWrapper GetGlimmerXMLWrapper() {
  return {"<atem:parameter name=\"", "\">", "", "</atem:parameter>\n"};
}

}  // namespace converter_ext
}  // namespace xgrammar
