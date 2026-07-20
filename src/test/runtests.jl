using Test

println("="^60)
println("Noiseless Filter — Test Suite")
println("="^60)

@time begin
    include("test_compile.jl")
    include("test_unit.jl")
    include("test_smcmc.jl")
end

println("\n✓ All tests completed.")
