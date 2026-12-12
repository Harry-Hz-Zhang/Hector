module;

#include <string>
#include <vector>

module hector.core;

namespace hector {

std::vector<std::string> Database::TableNames() const {
    std::vector<std::string> names;
    names.reserve(tables.size());
    for (const auto &[name, table] : tables) {
        names.push_back(name);
    }
    return names;
}

} // namespace hector
