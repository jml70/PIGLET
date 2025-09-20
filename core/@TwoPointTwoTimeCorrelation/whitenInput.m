function input_white = whitenInput(obj, L, input_vec, n_stdev)
    % evaluate the whitened input
    %   y* = L' * max(-n_stdev, min(L * y, +n_stdev)
    % so that any element of
    %   w  = L' * y
    % does not exeed n_stdev. if n_stdev is infinite, then
    %  y* = L' * L * y
     
    input_rank      = size(L,2);
    kernel_rank     = size(L,1);
    input_white     = L * input_vec(:);
    % avoid numerical errors by limiting extreme events
    fprintf('      POD coefficient rms = %g\n', rms(input_white));
    fprintf('      POD coefficient max = %g\n', max(abs(input_white)));
    input_white     = max(-n_stdev, min(n_stdev, input_white));
    n_clipped       = nnz(abs(input_white) == n_stdev);
    fprintf('      clipped %d/%d coefficients at %0.1f sigma, %0.2f%% below threshold\n', ...
        n_clipped, kernel_rank, n_stdev, (1-n_clipped/kernel_rank)*100);
    % solve K_yy*y_white = y_vec
    input_white     = L' * input_white(:);
end
