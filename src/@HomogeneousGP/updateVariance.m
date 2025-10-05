function uvar = updateVariance(obj)
    % update the single-point variance R00 from the kernel
    % This should be called after changing the kernel parameters
    % The variance is stored in obj.R00
    kernel  = obj.kernel();
    obj.R00 = mean(real(kernel), [3 4 5]); % 3 x 3
    uvar    = diag(obj.R00);
end