VERBOSE = Ref(1)

function set_verbosity!(v)
    VERBOSE[] = v
end

function report(kind, path; fields...)
    if VERBOSE[] >= 1
        println("$kind: ", join(["$k=$v" for (k, v) in fields], " "), " → $path")
    end
end

function report_row(values...)
    VERBOSE[] >= 1 && println("  ", join(values, " "))
end

function log_detail(values...)
    VERBOSE[] >= 2 && println("    ", join(values, " "))
end

function report_save(path)
    println("→ $path")
end
