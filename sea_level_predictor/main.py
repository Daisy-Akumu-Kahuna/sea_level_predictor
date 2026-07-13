import sea_level_predictor
import test_module

if __name__ == "__main__":
    print("=" * 60)
    print("SEA LEVEL PREDICTOR")
    print("=" * 60)
    
    # Run the visualization
    print("\nGenerating sea level rise visualization...")
    print("-" * 40)
    sea_level_predictor.main()
    
    # Run the unit tests
    print("\n" + "=" * 60)
    print("RUNNING TESTS")
    print("=" * 60)
    test_module.run_tests()