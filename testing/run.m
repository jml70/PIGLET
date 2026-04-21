%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Run test suite for PIGLET
addpath([pwd '/../']);
makepath;

import matlab.unittest.TestSuite
import matlab.unittest.TestRunner
import matlab.unittest.plugins.TestReportPlugin

%% Create test suite
suite = [];
% add more test classes as needed
%suite = [suite, TestSuite.fromClass(?ChannelGPTest)];
%suite = [suite, TestSuite.fromClass(?IsotropicGPTest)];
%suite = [suite, TestSuite.fromClass(?HomogeneousGPTest)];
suite = TestSuite.fromMethod(?HomogeneousGPTest, 'testAccelerationFieldGradient');
%% Create test runner
runner = TestRunner.withTextOutput;

% Add test report plugin (optional)
%runner.addPlugin(TestReportPlugin.producingHTML('test_results'));

%% Run the tests
results = runner.run(suite);

%% Display summary
fprintf('\nTest Summary:\n');
fprintf('Total tests: %d\n', length(results));
fprintf('Passed: %d\n', sum([results.Passed]));
fprintf('Failed: %d\n', sum([results.Failed]));
fprintf('Incomplete: %d\n', sum([results.Incomplete]));

% Final status
if all([results.Passed])
    fprintf('All tests passed!\n');
else
    fprintf('Some tests failed!\n');
end