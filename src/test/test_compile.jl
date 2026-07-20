using Test

SRC = joinpath(@__DIR__, "..")

@testset "Compilation" begin
    @testset "utils" begin
        @test include(joinpath(SRC, "utils", "utils.jl")) !== nothing
        @test include(joinpath(SRC, "utils", "logger.jl")) !== nothing
    end

    @testset "model.jl" begin
        for ex in ["ex0", "ex1", "ex2", "ex3", "ex4"]
            @testset "$ex" begin
                @test include(joinpath(SRC, ex, "model.jl")) !== nothing
            end
        end
    end

    @testset "model_bl.jl" begin
        for ex in ["ex1", "ex2", "ex3", "ex4"]
            @testset "$ex" begin
                @test include(joinpath(SRC, ex, "model_bl.jl")) !== nothing
            end
        end
    end
end
